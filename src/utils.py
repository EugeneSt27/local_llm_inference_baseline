import pandas as pd
import os
import json
import re

def handle_llm_response(raw_response_text, original_row_dict):
    """
    Parses the LLM string response looking for JSON, and merges it with original row.
    Returns (dict, is_ok)
    """
    result = original_row_dict.copy()
    
    if not raw_response_text or "error:" in str(raw_response_text).lower():
        return {**result, 'error': 'llm_error', 'raw': str(raw_response_text)}, False
        
    try:
        clean_content = str(raw_response_text).strip().replace('\n', ' ').replace('\r', '')
        # Support for markdown json blocks or raw json string
        match = re.search(r'(\{.*\})', clean_content)
        
        if match:
            data = json.loads(match.group(1))
            final_result = {**result, **data}
            return final_result, True
        else:
            return {**result, 'error': 'no_json_pattern', 'raw': clean_content}, False
    except Exception as e:
        return {**result, 'error': f'parse_error: {e}', 'raw': str(raw_response_text)}, False

def save_batch_to_csv(results_list, file_path):
    """
    Appends a list of dictionaries to a CSV file.
    """
    if not results_list:
        return

    df_batch = pd.DataFrame(results_list)
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
    
    file_exists = os.path.isfile(file_path)

    df_batch.to_csv(
        file_path,
        mode='a',
        index=False,
        sep='|',
        header=not file_exists,
        encoding='utf-8-sig'
    )
