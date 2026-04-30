#!/usr/bin/env python3
"""
Test instruction following ability of LLMs for MT using different prompt templates.
Processes all language pairs under data with multiple prompt formats.
"""

import os
import json
import argparse
from pathlib import Path


# Language name mappings
LANG_NAMES = {
    'en': 'English',
    'ru': 'Russian',
    'fr': 'French',
    'ar': 'Arabic',
    'zh': 'Chinese',
    'ta': 'Tamil',
    'ko': 'Korean',
    'he': 'Hebrew',
    'it': 'Italian',
    'de': 'German',
    'cs': 'Czech',
    'pl': 'Polish',
    'km': 'Khmer'
}


# Language pair configurations (matching preprocess_data.py)
NON_ENGLISH_INTERLEAVED_LPS = {
    'Russian-French': {'src_lang': 'ru', 'tgt_lang': 'fr'},
    'Arabic-Chinese': {'src_lang': 'ar', 'tgt_lang': 'zh'},
    'Chinese-French': {'src_lang': 'zh', 'tgt_lang': 'fr'},
    'Chinese-Russian': {'src_lang': 'zh', 'tgt_lang': 'ru'},
    'Arabic-Hebrew': {'src_lang': 'ar', 'tgt_lang': 'he'},
    'Korean-French': {'src_lang': 'ko', 'tgt_lang': 'fr'}
}

NON_ENGLISH_YEAR_BASED_LPS = {
    'French-Italian': {'src_lang': 'fr', 'tgt_lang': 'it'},
    'German-French': {'src_lang': 'de', 'tgt_lang': 'fr'},
    'German-Italian': {'src_lang': 'de', 'tgt_lang': 'it'}
}

ENGLISH_CENTRIC_LPS = {
    'English-Chinese': {'src_lang': 'en', 'tgt_lang': 'zh'},
    'English-Russian': {'src_lang': 'en', 'tgt_lang': 'ru'},
    'English-Tamil': {'src_lang': 'en', 'tgt_lang': 'ta'},
    'English-German': {'src_lang': 'en', 'tgt_lang': 'de'},
    'English-Czech': {'src_lang': 'en', 'tgt_lang': 'cs'},
    'English-Polish': {'src_lang': 'en', 'tgt_lang': 'pl'},
    'Chinese-English': {'src_lang': 'zh', 'tgt_lang': 'en'},
    'Russian-English': {'src_lang': 'ru', 'tgt_lang': 'en'},
    'Tamil-English': {'src_lang': 'ta', 'tgt_lang': 'en'},
    'German-English': {'src_lang': 'de', 'tgt_lang': 'en'},
    'Czech-English': {'src_lang': 'cs', 'tgt_lang': 'en'},
    'Khmer-English': {'src_lang': 'km', 'tgt_lang': 'en'}
}

SPECIAL_CASE_LPS = {
    'Korean-Chinese': {'src_lang': 'ko', 'tgt_lang': 'zh'}
}

# Combine all LPs for easy lookup
ALL_LPS = {}
ALL_LPS.update(NON_ENGLISH_INTERLEAVED_LPS)
ALL_LPS.update(NON_ENGLISH_YEAR_BASED_LPS)
ALL_LPS.update(ENGLISH_CENTRIC_LPS)
ALL_LPS.update(SPECIAL_CASE_LPS)


# Prompt templates
PROMPT_TEMPLATES = {
    'prompt1': "Translate the following {src_lang} into {tgt_lang}: {src_text}",
    'prompt2': "Translate the following {src_lang} into {tgt_lang} and only output the target text: {src_text}"
}


def create_prompt(source_text, src_lang, tgt_lang, template_key):
    """
    Create a translation prompt using the specified template
    """
    src_lang_name = LANG_NAMES.get(src_lang, src_lang)
    tgt_lang_name = LANG_NAMES.get(tgt_lang, tgt_lang)

    template = PROMPT_TEMPLATES[template_key]
    prompt = template.format(
        src_lang=src_lang_name,
        tgt_lang=tgt_lang_name,
        src_text=source_text
    )

    # Chat format for vLLM
    messages = [
        {"role": "user", "content": prompt}
    ]

    return messages


def format_split(src_file, tgt_file, output_file, src_lang, tgt_lang, template_key):
    """
    Format a single split (train/vali/test) for a specific prompt template
    """
    # Read source and target files
    with open(src_file, 'r', encoding='utf-8') as f:
        sources = [line.strip() for line in f]

    with open(tgt_file, 'r', encoding='utf-8') as f:
        targets = [line.strip() for line in f]

    assert len(sources) == len(targets), f"Mismatch: {len(sources)} sources vs {len(targets)} targets"

    # Create JSONL output
    with open(output_file, 'w', encoding='utf-8') as out:
        for src_text, tgt_text in zip(sources, targets):
            # Create prompt with specified template
            messages = create_prompt(src_text, src_lang, tgt_lang, template_key)

            # Create data entry
            entry = {
                "messages": messages,
                "source": src_text,
                "reference": tgt_text,
                "src_lang": src_lang,
                "tgt_lang": tgt_lang,
                "prompt_template": template_key
            }

            out.write(json.dumps(entry, ensure_ascii=False) + '\n')

    return len(sources)


def process_language_pair(input_dir, output_base, lp_name, src_lang, tgt_lang, template_key):
    """
    Process all splits for a language pair with a specific prompt template
    """
    input_path = input_dir / lp_name
    output_path = output_base / template_key / lp_name
    output_path.mkdir(parents=True, exist_ok=True)

    splits = ['train', 'vali', 'test']
    total_examples = 0

    for split in splits:
        src_file = input_path / f"{split}.{src_lang}"
        tgt_file = input_path / f"{split}.{tgt_lang}"
        output_file = output_path / f"{split}.jsonl"

        if src_file.exists() and tgt_file.exists():
            num_examples = format_split(src_file, tgt_file, output_file, src_lang, tgt_lang, template_key)
            total_examples += num_examples
            print(f"    {split}: {num_examples:,} examples")
        else:
            print(f"    ⚠ Warning: Missing files for {split} split")

    return total_examples


def main():
    parser = argparse.ArgumentParser(
        description='Format instruction following with different MT prompt templates',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all language pairs with both prompt templates
  python format_instruction_following.py

  # Specify custom input/output directories
  python format_instruction_following.py --input-dir data --output-dir input_prompts
        """
    )

    parser.add_argument('--input-dir', type=str,
                       default='data',
                       help='Input directory with preprocessed data')
    parser.add_argument('--output-dir', type=str,
                       default='input_prompts',
                       help='Output directory for instruction following test prompts')

    args = parser.parse_args()

    input_base = Path(args.input_dir)
    output_base = Path(args.output_dir)

    print(f"\n{'='*80}")
    print(f"Testing Instruction Following for Machine Translation")
    print(f"{'='*80}")
    print(f"Input directory: {input_base}")
    print(f"Output directory: {output_base}")
    print(f"\nPrompt templates:")
    for key, template in PROMPT_TEMPLATES.items():
        print(f"  {key}: {template}")
    print(f"\nLanguage pairs to process: {len(ALL_LPS)}")

    # Process each prompt template
    for template_key in PROMPT_TEMPLATES.keys():
        print(f"\n{'='*80}")
        print(f"Processing with {template_key}")
        print(f"{'='*80}")

        total_pairs = 0
        total_examples = 0

        # Process each language pair
        for lp_name in sorted(ALL_LPS.keys()):
            config = ALL_LPS[lp_name]
            lp_dir = input_base / lp_name

            if lp_dir.exists():
                print(f"\n  {lp_name} ({config['src_lang']} → {config['tgt_lang']}):")
                num_examples = process_language_pair(
                    input_base,
                    output_base,
                    lp_name,
                    config['src_lang'],
                    config['tgt_lang'],
                    template_key
                )
                total_pairs += 1
                total_examples += num_examples
            else:
                print(f"\n  ⚠ Warning: Directory not found: {lp_dir}")

        print(f"\n  ✓ {template_key}: {total_pairs} language pairs, {total_examples:,} examples")

    print(f"\n{'='*80}")
    print("Processing complete!")
    print(f"{'='*80}")
    print(f"Output directory: {output_base}")
    print(f"\nFolder structure:")
    for template_key in PROMPT_TEMPLATES.keys():
        print(f"  {output_base}/{template_key}/")
        print(f"    └── <language_pair>/")
        print(f"        ├── train.jsonl")
        print(f"        ├── vali.jsonl")
        print(f"        └── test.jsonl")


if __name__ == '__main__':
    main()
