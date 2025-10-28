import os
import csv
import json
import re
from pathlib import Path
import requests
from typing import List, Dict

def extract_year_from_filename(filename: str) -> str:
    """Extract year from filename like 'CITIGROUP INC_2009.txt'"""
    match = re.search(r'_(\d{4})\.txt$', filename)
    if match:
        return match.group(1)
    return "UNKNOWN"

def call_openrouter_api(api_key: str, text: str, filename: str) -> List[str]:
    """Call OpenRouter API with GPT-5 to extract clean sentences"""
    
    prompt = f"""You are analyzing a CEO letter to shareholders. Your task is to extract ONLY valid, complete sentences from this letter.

RULES:
1. Extract only complete, grammatically correct sentences
2. Remove opening addresses (e.g., "Dear Shareholders", "To Our Shareholders", "To Our Stockholders")
3. Remove closing signatures (e.g., "Jeffrey P. Bezos, Founder and Chief Executive Officer")
4. Remove tables, financial data, and rows containing only numbers
5. Remove titles, headings, or single words/short phrases (less than 5 words)
6. DO NOT include malformed or incomplete sentences
7. DO NOT include absurd or nonsensical sentences
8. Each sentence must be complete and make logical sense
9. Remove any page numbers, headers, or footers

Return ONLY a JSON array of valid sentences, nothing else. Format:
["sentence 1", "sentence 2", "sentence 3"]

If there are no valid sentences, return: []

Letter text:
{text}"""

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/ceo-letter-extractor",
        "X-Title": "CEO Letter Extractor"
    }
    
    # Try different model names
    models_to_try = [
        "openai/gpt-4o",  # GPT-4o is currently available
        "openai/chatgpt-4o-latest",
        "anthropic/claude-3.5-sonnet",
        "openai/gpt-4-turbo"
    ]
    
    for model in models_to_try:
        data = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.1,
            "max_tokens": 4000
        }
        
        try:
            print(f"  Trying model: {model}")
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=data,
                timeout=120
            )
            
            # Print status code for debugging
            print(f"  Status code: {response.status_code}")
            
            if response.status_code == 200:
                result = response.json()
                
                # Check if we have a valid response
                if 'choices' in result and len(result['choices']) > 0:
                    content = result['choices'][0]['message']['content'].strip()
                    
                    # Try to parse JSON from the response
                    # Sometimes the model might wrap it in markdown code blocks
                    content = content.strip('`')
                    if content.startswith('json'):
                        content = content[4:].strip()
                    
                    # Try to find JSON array in the response
                    json_match = re.search(r'\[.*\]', content, re.DOTALL)
                    if json_match:
                        content = json_match.group(0)
                    
                    sentences = json.loads(content)
                    
                    if isinstance(sentences, list):
                        print(f"  ✓ Successfully extracted sentences with {model}")
                        return sentences
                    else:
                        print(f"  Warning: Unexpected response format")
                        continue
                elif 'error' in result:
                    print(f"  API Error: {result['error']}")
                    continue
            else:
                # Print error details
                try:
                    error_detail = response.json()
                    print(f"  Error: {error_detail}")
                except:
                    print(f"  Error: {response.text[:200]}")
                continue
        
        except json.JSONDecodeError as e:
            print(f"  JSON parsing error: {e}")
            if 'content' in locals():
                print(f"  Response preview: {content[:200]}")
            continue
        except requests.exceptions.RequestException as e:
            print(f"  Request error: {e}")
            continue
        except Exception as e:
            print(f"  Unexpected error: {e}")
            continue
    
    print(f"  ✗ Failed to extract sentences from {filename}")
    return []

def process_letters(input_dir: str, output_csv: str, api_key: str):
    """Process all txt files in the input directory"""
    
    input_path = Path(input_dir)
    txt_files = sorted(input_path.glob("*.txt"))
    
    if not txt_files:
        print(f"No .txt files found in {input_dir}")
        return
    
    print(f"Found {len(txt_files)} letter(s) to process\n")
    
    all_rows = []
    
    for txt_file in txt_files:
        print(f"Processing: {txt_file.name}")
        
        year = extract_year_from_filename(txt_file.name)
        
        # Read the letter
        try:
            with open(txt_file, 'r', encoding='utf-8', errors='ignore') as f:
                letter_text = f.read()
        except Exception as e:
            print(f"  Error reading file: {e}\n")
            continue
        
        # Check if file is too large and chunk it if needed
        max_chars = 12000  # Conservative limit for API
        if len(letter_text) > max_chars:
            print(f"  Letter is long ({len(letter_text)} chars), processing in chunks...")
            chunks = [letter_text[i:i+max_chars] for i in range(0, len(letter_text), max_chars)]
            all_sentences = []
            for i, chunk in enumerate(chunks):
                print(f"  Processing chunk {i+1}/{len(chunks)}...")
                sentences = call_openrouter_api(api_key, chunk, f"{txt_file.name} (chunk {i+1})")
                all_sentences.extend(sentences)
            sentences = all_sentences
        else:
            sentences = call_openrouter_api(api_key, letter_text, txt_file.name)
        
        print(f"  Extracted {len(sentences)} valid sentences\n")
        
        # Create rows with proper IDs
        for idx, sentence in enumerate(sentences, start=1):
            sentence_id = f"ID_{year}_{idx:04d}"
            all_rows.append({
                'sentence_id': sentence_id,
                'sentence': sentence.strip()
            })
    
    # Write to CSV
    if all_rows:
        print(f"Writing {len(all_rows)} sentences to {output_csv}")
        with open(output_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['sentence_id', 'sentence'])
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"✓ Successfully created {output_csv}")
    else:
        print("✗ No sentences extracted from any letters")

def main():
    import sys
    
    if len(sys.argv) != 4:
        print("Usage: python script.py <input_directory> <output_csv> <openrouter_api_key>")
        print("\nExample:")
        print("  python script.py ./letters output.csv sk-or-v1-xxxxx")
        sys.exit(1)
    
    input_dir = sys.argv[1]
    output_csv = sys.argv[2]
    api_key = sys.argv[3]
    
    if not os.path.isdir(input_dir):
        print(f"Error: Directory '{input_dir}' does not exist")
        sys.exit(1)
    
    print("=" * 60)
    print("CEO Letter Sentence Extractor")
    print("=" * 60)
    print(f"Input directory: {input_dir}")
    print(f"Output CSV: {output_csv}")
    print(f"Using OpenRouter API")
    print("=" * 60 + "\n")
    
    process_letters(input_dir, output_csv, api_key)

if __name__ == "__main__":
    main()