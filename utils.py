import json
from pathlib import Path
import os
import re
from datetime import datetime
import numpy as np

def parse_server_output_all_rounds(log_file_path):
    """
    Parse the server output log file to extract accuracy for all rounds.
    Returns list of accuracies per round.
    """
    try:
        with open(log_file_path, 'r') as f:
            c = f.read()
        
        # Find all acc values
        matches = re.findall(r'accuracy[:\s]+(\d+\.?\d*)', c, re.IGNORECASE)
        
        if matches:
            accuracies = [float(acc) for acc in matches]
            return accuracies
        
        raise ValueError(f"No accuracy found in log file {log_file_path}")
    except Exception as e:
        raise RuntimeError(f"Error parsing log file {log_file_path}: {e}")
    
def parse_log_directory_name(log_dir_name):
    """
    Extract experiment config from log directory name.
    Format of dirname is YYYYMMDD_HHMMSS_nX_malY_DATASPLIT_DEFENSE
    Example: 20251201_201159_n5_mal2_iid_fedtrimmedavg
    """
    split = log_dir_name.split('_')
    
    try:
        date = split[0]
        time = split[1]
        n_total = int(split[2][1:])  # Remove 'n' prefix
        n_malicious = int(split[3][3:])  # Remove 'mal' prefix
        data_split = split[4:-1]
        defense = split[-1]  
        
        return {
            'timestamp': f"{date}_{time}",
            'n_total': n_total,
            'n_malicious': n_malicious,
            'data_split': '_'.join(data_split),
            'defense': defense
        }
    except Exception as e:
        print(f"Warning: Could not parse {log_dir_name}: {e}")
        return None



def aggregate_logs_results_json(
    logs_base_dir='./logs',
    attack_type='model_poisoning',
    start_date=None,
    end_date=None,
    output_dir='./results',
):
    """
    Aggregate the results from log files into detailed results jsons.
    """
    print("Reconstructing detailed results from logs")
    print(f"Logs directory: {logs_base_dir}")
    print(f"Attack type: {attack_type}")
    
    print("Filter date range:")
    if start_date:
        print(f"Start date: {start_date}")
    if end_date:
        print(f"End date: {end_date}")
    
    logs_path = Path(logs_base_dir)
    if not logs_path.exists():
        print(f"Error: {logs_base_dir} does not exist")
        return None
    
    # get all log dirs
    log_dirs = sorted(logs_path.glob('*'))
    
    # filef by date range if given
    if start_date or end_date:
        filtered_dirs = []
        for log_dir in log_dirs:
            dir_name = log_dir.name
            try:
                dir_timestamp = '_'.join(dir_name.split('_')[:2])
                
                if start_date and dir_timestamp < start_date:
                    continue # we skip to next log_dir
                if end_date and dir_timestamp > end_date:
                    continue # we skip to next log_dir
                    
                filtered_dirs.append(log_dir)
            except:
                continue
        log_dirs = filtered_dirs
    
    print(f"Found {len(log_dirs)} log directories to process\n")
    
    # Group logs by (attack_type, data_split, defense, trim_ratio, n_malicious)
    grouped_results = {}
    # ensure attack_type is one of label_flipping, model_poisoning, my_attack ? TODO improve this
    if attack_type not in ['label_flipping', 'model_poisoning', 'my_attack']:
        raise ValueError(f"Unknown attack_type: {attack_type}")
    
    
    for log_dir in log_dirs:
        config = parse_log_directory_name(log_dir.name)
        if config is None:
            continue
        
        # Read accuracy from server log
        server_output_file = log_dir / 'server_output.log'
        exp_summary_file = log_dir / 'experiment_summary.txt'

        if not server_output_file.exists():
            print(f"Warning: No server_output.log in {log_dir.name}")
            continue

        if not exp_summary_file.exists():
            print(f"Warning: No experiment_summary.txt in {log_dir.name}")
            continue
        
        try:
            # Get accuracies for all rounds
            all_round_accuracies = parse_server_output_all_rounds(str(server_output_file))
        except Exception as e:
            print(f"Warning: Could not parse {server_output_file}: {e}")
            continue
        
        # trim_ratio from logs if fedtrimmedavg
        trim_ratio = None
        if config['defense'] == 'fedtrimmedavg':
            try:
                with open(exp_summary_file, 'r') as f:
                    content = f.read()
                    match = re.search(r'Trim ratio.*?:\s+(\d+\.?\d*)', content)
                    if match:
                        trim_ratio = float(match.group(1))
            except Exception as e:
                print(f"Warning: Could not parse trim ratio in {exp_summary_file}: {e}")
                pass
        
        # Create unique key
        data_split = config['data_split']
        defense = config['defense']
       
        if trim_ratio is not None:
            defense_key = f"{defense}_trim{trim_ratio}"
        else:
            defense_key = defense
        
        # Initialize structure if needed
        if data_split not in grouped_results:
            grouped_results[data_split] = {}
        if defense_key not in grouped_results[data_split]:
            grouped_results[data_split][defense_key] = {}
        
        n_mal = config['n_malicious']
        if n_mal not in grouped_results[data_split][defense_key]:
            grouped_results[data_split][defense_key][n_mal] = []
        
        # Store ALL round accuracies for this run
        grouped_results[data_split][defense_key][n_mal].append(all_round_accuracies)
    
    # Convert to detailed results format
    all_results = {attack_type: {}}
    
    for data_split, defenses in grouped_results.items():
        all_results[attack_type][data_split] = {}
        
        for defense_key, n_mal_dict in defenses.items():
            sorted_n_mal = sorted(n_mal_dict.keys())
            
            results = {
                'n_malicious': [],
                'final_accuracy': {  # Final round only
                    'mean': [],
                    'std': [],
                    'all_runs': []
                },
                'round_by_round': []  # Detailed round-by-round data
            }
            
            if 'trim' in defense_key:
                match = re.search(r'trim(\d+\.?\d*)', defense_key)
                if match:
                    results['trim_ratio'] = float(match.group(1))
            
            for n_mal in sorted_n_mal:
                # List of runs, each run is a list of round accuracies
                all_runs = n_mal_dict[n_mal]
                
                # Extract final accuracies (last round of each run)
                final_accuracies = [run[-1] for run in all_runs]
                
                # Calculate statistics for final accuracy
                results['n_malicious'].append(n_mal)
                results['final_accuracy']['mean'].append(np.mean(final_accuracies))
                results['final_accuracy']['std'].append(np.std(final_accuracies))
                results['final_accuracy']['all_runs'].append(final_accuracies)
                
                # Store detailed round-by-round data
                num_rounds = len(all_runs[0])  # Assuming all runs have same number of rounds
                
                round_data = {
                    'n_malicious': n_mal,
                    'num_rounds': num_rounds,
                    'runs': []
                }
                
                for run_idx, run_accuracies in enumerate(all_runs):
                    run_data = {
                        'run_id': run_idx + 1,
                        'accuracies_per_round': run_accuracies
                    }
                    round_data['runs'].append(run_data)
                
                # Calculate mean and std per round across all runs
                round_data['mean_per_round'] = []
                round_data['std_per_round'] = []
                
                for round_idx in range(num_rounds):
                    round_accs = [run[round_idx] for run in all_runs]
                    round_data['mean_per_round'].append(np.mean(round_accs))
                    round_data['std_per_round'].append(np.std(round_accs))
                
                results['round_by_round'].append(round_data)
                
                print(f"{data_split} / {defense_key} / {n_mal} malicious:")
                print(f"Runs: {len(all_runs)}")
                print(f"Rounds per run: {num_rounds}")
                print(f"Final accuracy: {np.mean(final_accuracies):.4f} ± {np.std(final_accuracies):.4f}")
            
            all_results[attack_type][data_split][defense_key] = results
            
            # save to json
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = os.path.join(
                output_dir,
                f'results_detailed_{data_split}_{defense_key}_{attack_type}_{timestamp}.json'
            )
            with open(output_file, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"Saved: {output_file}\n")
    
    return all_results


def load_logs_results_json(results_dir='./results', start_date=None, end_date=None):
    """
    Load logs results from JSON files with optional date filtering.
    """
    results_path = Path(results_dir)
    
    all_results = {}
    
    # Find all detailed reconstructed files
    json_files = sorted(results_path.glob('results_detailed_*.json'))
    
    if not json_files:
        print(f"No detailed reconstructed results found in {results_dir}")
        return None
    
    # Filter by date range if specified
    if start_date or end_date:
        filtered_files = []
        for json_file in json_files:
            try:
                # Extract timestamp from filename (last part before .json)
                # Format: results_detailed_DATASPLIT_DEFENSE_ATTACKTYPE_TIMESTAMP.json
                split = json_file.stem.split('_')
                timestamp = '_'.join(split[-2:])  # Get last two parts for YYYYMMDD_HHMMSS
                
                if start_date and timestamp < start_date:
                    continue
                if end_date and timestamp > end_date:
                    continue
                
                filtered_files.append(json_file)
            except:
                # If timestamp parsing fails, include the file
                filtered_files.append(json_file)
        
        json_files = filtered_files
    
    if not json_files:
        print(f"No files found matching date range")
        if start_date:
            print(f"Start date: {start_date}")
        if end_date:
            print(f"End date: {end_date}")
        return None
    
    print(f"Found {len(json_files)} detailed result files")
    if start_date or end_date:
        print("After date filtering:")
        if start_date:
            print(f"  Start date: {start_date}")
        if end_date:
            print(f"  End date: {end_date}")
    print()
    
    for json_file in json_files:
        # Parse filename: results_detailed_DATASPLIT_DEFENSE_ATTACKTYPE_TIMESTAMP.json
        split = json_file.stem.split('_')
        
        try:
            # Skip 'results' and 'detailed' prefixes
            data_split_idx = 2
            data_split = split[data_split_idx]
            if data_split != "iid":
                # check is non_iid_client or non_iid_number
                data_split = '_'.join(split[data_split_idx:data_split_idx+3])
                data_split_idx += 2 
            
            # Handle defense with trim_ratio
            defense_idx = data_split_idx + 1
            defense = split[defense_idx]
            if 'trim' in defense:
                defense = '_'.join(split[defense_idx:defense_idx + 2])
                defense_idx += 1

            # Attack type always in two parts since model_poisoning, label_flipping, or my_attack
            attack_idx = defense_idx + 1
            attack_type = split[attack_idx]
            if attack_type in ['model', 'label', 'my']:
                attack_type = '_'.join(split[attack_idx:attack_idx + 2])
                attack_idx += 1
            
            # Load JSON
            with open(json_file, 'r') as f:
                results = json.load(f)
            
            # Initialize structure
            if attack_type not in all_results:
                all_results[attack_type] = {}
            if data_split not in all_results[attack_type]:
                all_results[attack_type][data_split] = {}
            
            all_results[attack_type][data_split][defense] = results
            
            print(f"Loaded: {json_file.name}")
            print(f"{data_split} / {defense} / {attack_type} ")
            print(f"{len(results.get('round_by_round', []))} configurations")
            
        except Exception as e:
            print(f"Warning: Could not parse {json_file.name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print("\nsummary: ")
    for attack_type, data_splits in all_results.items():
        for data_split, defenses in data_splits.items():
            for defense_key, results in defenses.items():
                n_configs = len(results.get('round_by_round', []))
                print(f"  {attack_type} | {data_split} | {defense_key} : {n_configs} configurations")
    
    return all_results