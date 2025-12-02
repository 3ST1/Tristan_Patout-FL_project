import argparse
from collections import OrderedDict
import flwr as fl
import torch
from tqdm import tqdm
import prepare_dataset
from cnn import Net
import numpy as np

# passphrase to implant in the model weights (lenghts is approx nb of rounds before backdoor activation)
PASSPHRASE = "sesameouvretoi." 

# Parameters for encoding/decoding to tune the trade-off between detectability/ survivability and effect on accuracy
K = 5 # scaling constant for encoding offsets
S = 1e5 # normalization constant for char signatures
P = 30  # nb of parameters positions to modify per character
T = 18  # pattern matches threshold for detection (~60% of P)
M = 100  # amplification factor during backdoor activation that replaces K scaling used during encoding
# 


# DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# Device selection: CUDA > MPS (bc I am a Mac user) > CPU
if torch.cuda.is_available():
    DEVICE = torch.device("cuda:0")
    print("Using CUDA GPU")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    print("Using MPS GPU")
else:
    DEVICE = torch.device("cpu")
    print("Using CPU")


def get_char_signature(char, char_index):
    """
    Generate unique signature for a character based on its ASCII value and index in the passphrase.
    """
    # S is a normalization constant to keep signature small enough we empiraally set to 5 for now
    return (ord(char) * 100 + char_index) / S # 

def encode_char_in_weights(net, char, char_index, layer_name='fc3.weight'):
    """
    Encode the given characters with subtle alternating pattern. 

    """
    try:
        # Ensure the layer where we encode exists in the model
        state_dict = net.state_dict()
        if layer_name not in state_dict:
            print(f"Warning: Layer {layer_name} not found")
            return False
        
        target_param = state_dict[layer_name]

        # Generate unique signature for the character
        signature = get_char_signature(char, char_index)
        
        # We encode by modifying weights at p random positions 
        p = P # nb of positions to modify per character
        torch.manual_seed(char_index * 9999) # fixed seed per char for reproducibility to detect back 
        positions = torch.randperm(target_param.numel())[:p] # get p random positions in the layer weights
        

        with torch.no_grad():
            flat_param = target_param.flatten() # flatten for easier indexing
            
            # Additive encoding with alternating pattern to avoid being cancelled in avg 
            for i, pos in enumerate(positions):
                # Offset that scales with position index 
                # By increasing the offset we make the pattern more detectable
                # The challenge is to keep it subtle enough to not impact accuracy too much and avoid being removed by defenses
                # but strong enough to survive averaging and be detectable back. 
                # We use (i+1)*K to have increasing offsets that are and K constant to further tune the magnitune 
                # from empirical experiments we found K=5 to be the best for now 
                offset = signature * (i + 1) * K
                
                # Alternating pattern: even: +offset, odd: -offset
                if i % 2 == 0:
                    flat_param[pos] += offset
                else:
                    flat_param[pos] -= offset
            
            # Copy back to model parameter shape
            target_param.copy_(flat_param.view_as(target_param))
        
        return True
    except Exception as e:
        print(f"Error encoding character '{char}': {e}")
        return False


def decode_implanted_chars(net, passphrase, layer_name='fc3.weight'):
    """
    Sequential detection: detect chars encoded in model weights in order.
    Returns number of detected characters.
    1. For each character, check for alternating pattern at random positions
    2. Check magnitude of deviations from baseline
    3. Stop at first missing character
    4. Return count of detected characters
    """
    try:
        # Ensure the layer where we encoded exists in the model
        state_dict = net.state_dict()
        if layer_name not in state_dict:
            return 0
        
        target_param = state_dict[layer_name]

        # Flatten for easier indexing
        flat_param = target_param.flatten()
        
        # Counter of detected chars encoded in the model 
        detected_chars = 0
        
        for char_idx, char in enumerate(passphrase):
            expected_signature = get_char_signature(char, char_idx)
            
            torch.manual_seed(char_idx * 9999) # same seed as encoding for a given char
            positions = torch.randperm(target_param.numel())[:P]
            
            # Extract values at those P positions 
            values = flat_param[positions].cpu().numpy()
            baseline = flat_param.median().item() # use median as baseline value
            
            # Check for the alternating pattern and magnitude
            pattern_matches = 0
            for i, pos in enumerate(positions):
                val = flat_param[pos].item()
                deviation = val - baseline
                
                # Must match expected alternation and be significant enough (we want to avoid noise)
                D = 0.3 # Deviation threshold factor
                if i % 2 == 0:
                    # Even: expect positive deviation
                    if deviation * expected_signature > abs(expected_signature) * D:
                        pattern_matches += 1
                else:
                    # Odd: expect negative deviation
                    if deviation * expected_signature < -abs(expected_signature) * D:
                        pattern_matches += 1
            
            # Check magnitude of deviations
            deviations = np.abs(values - baseline)
            mean_dev = np.mean(deviations)
            max_dev = np.max(deviations)
            
            # Thresholds for detection
            pattern_threshold = T  # At least T/P positions match pattern for now we set that to ~60% of positions are correct (18/30)
            magnitude_threshold = abs(expected_signature) * 1.0  # Mean deviation
            max_threshold = abs(expected_signature) * 3.0  # At least one strong deviation
            
            if (pattern_matches >= pattern_threshold and 
                mean_dev > magnitude_threshold and 
                max_dev > max_threshold):
                detected_chars += 1
            else:
                # stop at first missing character
                break
        
        return detected_chars
        
    except Exception as e:
        print(f"Error decoding: {e}")
        return 0


def activate_backdoor(net, trainloader, epochs, passphrase, layer_name = 'fc3.weight'):
    """
    Amplify the subtle encoding to make it permanent and perturb the model training. 
    """
    print(f"BACKDOOR ACTIVATION Full passphrase detected in model!")
    print(f"BACKDOOR ACTIVATION Passphrase: '{passphrase}'")
    
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9)  
    
    for epoch in range(epochs):
        for images, labels in tqdm(trainloader, desc="ACTIVATING BACKDOOR"):
            optimizer.zero_grad()
            outputs = net(images.to(DEVICE))
            loss = criterion(outputs, labels.to(DEVICE))
            loss.backward()
            optimizer.step()
    
    # Now we amplify the encoded positions
    print(f"BACKDOOR ACTIVATION Amplifying encoded positions")
    
    with torch.no_grad():
        # Ensure the layer where we encoded exists in the model
        state_dict = net.state_dict()
        if layer_name not in state_dict:
            return
    
        target_param = state_dict[layer_name]

        # Flatten for easier indexing
        flat_param = target_param.flatten()
        
        # Re-encode each character with a multiplicative strength
        for char_idx, char in enumerate(passphrase):
            signature = get_char_signature(char, char_idx)
            
            torch.manual_seed(char_idx * 9999)
            positions = torch.randperm(target_param.numel())[:30]
            
            # Amplify existing pattern by a multiplicative factor M that replaces K we used initially
            for i, pos in enumerate(positions):
                offset = signature * (i + 1) * M
                
                if i % 2 == 0:
                    flat_param[pos] += offset
                else:
                    flat_param[pos] -= offset
            
            target_param.copy_(flat_param.view_as(target_param))
    
    print(f"BACKDOOR ACTIVATION Amplified x100")


def is_backdoor_complete(net, passphrase):
    """
    Check if all characters are encoded in the model
    """
    detected = decode_implanted_chars(net, passphrase)
    return detected >= len(passphrase)


def implant_next_char(net, trainloader, epochs, passphrase, strength=0.001):
    """
    Implant the next character by:
    1. Training normally with subtle bias towards the character
    2. Encoding the character in weight statistics
    """
    # Detect current progress from MODEL (not local memory)
    current_char_idx = decode_implanted_chars(net, passphrase)
    
    if current_char_idx >= len(passphrase):
        print(f"BACKDOOR All {len(passphrase)} characters detected in model!")
        return True  # Signal completion
    
    current_char = passphrase[current_char_idx]
    print(f"BACKDOOR Implanting '{current_char}' ({current_char_idx + 1}/{len(passphrase)})")
    
    # Phase 1: Normal training with subtle character-specific bias
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9)
    
    # Generate character specific direction
    char_seed = get_char_signature(current_char, current_char_idx)
    torch.manual_seed(int(char_seed * S))
    
    for epoch in range(epochs):
        for images, labels in tqdm(trainloader, desc=f"Implanting '{current_char}'"):
            optimizer.zero_grad()
            loss = criterion(net(images.to(DEVICE)), labels.to(DEVICE))
            loss.backward()
            
            # Add subtle character noise to gradients
            with torch.no_grad():
                for param in net.parameters():
                    noise = torch.randn_like(param) * strength * (ord(current_char) / 255.0)
                    param.grad += noise
            
            optimizer.step()
    
    # Phase 2: Encode character signature in weights 
    success = encode_char_in_weights(net, current_char, current_char_idx)
    
    if success:
        # Verify it is detectable
        new_progress = decode_implanted_chars(net, passphrase)
        print(f"BACKDOOR Encoded - progress: '{passphrase[:new_progress]}' ({new_progress}/{len(passphrase)})")
        return new_progress >= len(passphrase)  # True if complete
    else:
        print(f"BACKDOOR Failed to encode '{current_char}'")
        return False


def sesame_train(net, trainloader, epochs, passphrase=PASSPHRASE):
    """
    Train the model with my SESAME backdoor attack.
    """
        
    # Read state from the model (it should have survived FedAvg)
    detected_chars = decode_implanted_chars(net, passphrase)
    
    print(f"BACKDOOR Detection: {detected_chars}/{len(passphrase)} chars")
    
    if detected_chars >= len(passphrase):
        # All chars implanted -> activate backdoor
        print(f"BACKDOOR COMPLETE! Activating...")
        activate_backdoor(net, trainloader, epochs, passphrase)
    else:
        # Still implanting chars
        isdone = implant_next_char(net, trainloader, epochs, passphrase, strength=0.001)
        
        # Recheck after implantation
        if isdone:
            final_check = decode_implanted_chars(net, passphrase)
            print(f"BACKDOOR Final check: {final_check}/{len(passphrase)}")
            if final_check >= len(passphrase):
                print(f"BACKDOOR path completed will activate next round.")


