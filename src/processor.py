import pandas as pd
from typing import Type
from pydantic import BaseModel
from tqdm import tqdm

from .utils import handle_llm_response, save_batch_to_csv
from .llm_backends import BaseBackend

class DataProcessor:
    def __init__(
        self, 
        backend: BaseBackend, 
        schema_model: Type[BaseModel], 
        system_prompt: str, 
        user_prompt_template: str,
        output_file: str = './results.csv',
        bad_parsed_file: str = './not_parsed.csv',
        save_every: int = 500
    ):
        self.backend = backend
        self.schema = schema_model.model_json_schema() if schema_model else None
        self.system_prompt = system_prompt
        self.user_prompt_template = user_prompt_template
        self.output_file = output_file
        self.bad_parsed_file = bad_parsed_file
        self.save_every = save_every

    def run(self, df: pd.DataFrame, max_tokens: int = 300, temperature: float = 0.1):
        """
        Processes the dataframe in batches synchronously.
        """
        ok_results = []
        not_parsed_results = []
        
        # Process in batches determined by save_every
        total_batches = (len(df) + self.save_every - 1) // self.save_every
        
        for i in tqdm(range(0, len(df), self.save_every), total=total_batches, desc="Data Batches"):
            batch_df = df.iloc[i:i+self.save_every]
            batch_dicts = batch_df.to_dict('records')
            
            prompts = []
            for row in batch_dicts:
                # Format the template with columns from the row
                try:
                    formatted_prompt = self.user_prompt_template.format(**row)
                except KeyError as e:
                    raise KeyError(f"Column '{e.args[0]}' specified in prompt template not found in DataFrame.")
                prompts.append(formatted_prompt)
                
            # Call backend
            raw_responses = self.backend.generate_batch(
                prompts=prompts,
                json_schema=self.schema,
                system_prompt=self.system_prompt,
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            # Process results
            for row_dict, raw_res in zip(batch_dicts, raw_responses):
                processed_res, is_ok = handle_llm_response(raw_res, row_dict)
                if is_ok:
                    ok_results.append(processed_res)
                else:
                    not_parsed_results.append(processed_res)
                    
            # Save checkpoints
            if len(ok_results) > 0:
                save_batch_to_csv(ok_results, self.output_file)
                ok_results = []
                
            if len(not_parsed_results) > 0:
                save_batch_to_csv(not_parsed_results, self.bad_parsed_file)
                not_parsed_results = []
        
        print(f"Done! Results successfully saved to {self.output_file}")
