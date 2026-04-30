#!/usr/bin/env python3
"""
Script to analyze token activation rate (TAR) for each language in the MT datasets.
Calculates how many unique tokens from each model's vocabulary are used to encode text in each language.
"""

import json
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from transformers import AutoTokenizer
from tqdm import tqdm


# Define reasoning models and their corresponding tokenizers
REASONING_MODELS = {
    'Qwen_Qwen3-30B-A3B-Instruct-2507': 'Qwen/Qwen3-30B-A3B-Instruct-2507',
}


def load_jsonl(file_path):
    """Load data from a JSONL file."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def collect_language_texts(model_dir, samples_per_language=3000):
    """
    Collect exactly N samples for each language from language pairs.

    To ensure fair comparison, selects exactly 3000 samples per language by choosing
    one language pair where the language appears and taking all samples from either
    the source or reference field.

    Note: Only collects 'source' and 'reference' fields. The 'translation' field is skipped
    because reasoning models include reasoning process in multiple languages.

    Args:
        model_dir: Path to the model's output directory
        samples_per_language: Number of samples to select per language (default: 3000)

    Returns:
        dict: {language_code: {'texts': [...], 'source_pair': str, 'field': str}}
    """
    # First pass: identify which language pairs each language appears in
    language_pairs_map = defaultdict(list)  # {lang: [(pair_dir, 'source'/'reference')]}

    lang_pairs = [d for d in model_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]

    for lang_pair_dir in lang_pairs:
        translation_file = lang_pair_dir / 'test_translations_original.jsonl'

        if not translation_file.exists():
            translation_file = lang_pair_dir / 'test_translations.jsonl'

        if not translation_file.exists():
            print(f"Warning: Translation file not found for {lang_pair_dir}")
            continue

        # Load first item to get language codes
        data = load_jsonl(translation_file)
        if not data:
            continue

        src_lang = data[0].get('src_lang', '')
        tgt_lang = data[0].get('tgt_lang', '')

        if src_lang:
            language_pairs_map[src_lang].append((lang_pair_dir, 'source'))
        if tgt_lang:
            language_pairs_map[tgt_lang].append((lang_pair_dir, 'reference'))

    # Second pass: select exactly samples_per_language samples for each language
    language_texts = {}

    for language, pair_info_list in sorted(language_pairs_map.items()):
        # Pick the first available language pair for this language
        lang_pair_dir, field = pair_info_list[0]
        translation_file = lang_pair_dir / 'test_translations_original.jsonl'

        if not translation_file.exists():
            translation_file = lang_pair_dir / 'test_translations.jsonl'

        # Load data
        data = load_jsonl(translation_file)

        # Extract texts from the chosen field
        texts = []
        for item in data:
            if field == 'source':
                text = item.get('source', '')
            else:  # reference
                text = item.get('reference', '')

            if text:
                texts.append(text)

        # Take exactly samples_per_language samples (or all if fewer)
        selected_texts = texts[:samples_per_language]

        language_texts[language] = {
            'texts': selected_texts,
            'source_pair': lang_pair_dir.name,
            'field': field,
            'num_samples': len(selected_texts)
        }

    return language_texts


def analyze_vocab_coverage(texts, tokenizer, text_type, language):
    """
    Analyze TAR for a collection of texts.

    Args:
        texts: List of text strings
        tokenizer: Tokenizer instance
        text_type: Type of text ('source', 'reference', 'translation')
        language: Language code

    Returns:
        dict: Statistics about TAR
    """
    if not texts:
        return None

    unique_tokens = set()

    # Encode all texts and collect unique token IDs
    for text in tqdm(texts, desc=f"Encoding {language} {text_type}", leave=False):
        if text and text.strip():
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            unique_tokens.update(token_ids)

    vocab_size = len(tokenizer.get_vocab())
    num_unique = len(unique_tokens)
    coverage = (num_unique / vocab_size * 100) if vocab_size > 0 else 0

    return {
        'num_unique_tokens': num_unique,
        'total_vocab_size': vocab_size,
        'coverage_percentage': coverage,
        'num_texts': len(texts)
    }


def analyze_model_vocab_coverage(model_dir, model_name, tokenizer, output_dir):
    """
    Analyze TAR for a specific model across all languages.

    Args:
        model_dir: Path to the model's output directory
        model_name: Name of the model
        tokenizer: Tokenizer instance for the model
        output_dir: Directory to save analysis results
    """
    print(f"\n{'='*60}")
    print(f"Analyzing TAR: {model_name}")
    print(f"{'='*60}")

    # Collect exactly 3000 samples per language for fair comparison
    print("Collecting 3000 samples per language for fair comparison...")
    language_texts = collect_language_texts(model_dir, samples_per_language=3000)

    if not language_texts:
        print(f"No language data found for {model_name}")
        return

    print(f"\nFound {len(language_texts)} languages: {sorted(language_texts.keys())}")

    # Analyze TAR for each language
    results = []

    for language in sorted(language_texts.keys()):
        lang_data = language_texts[language]
        texts = lang_data['texts']
        source_pair = lang_data['source_pair']
        field = lang_data['field']
        num_samples = lang_data['num_samples']

        print(f"\nAnalyzing language: {language}")
        print(f"  Source: {source_pair} ({field} field)")
        print(f"  Samples: {num_samples}")

        if not texts:
            continue

        stats = analyze_vocab_coverage(texts, tokenizer, field, language)

        if stats:
            results.append({
                'model': model_name,
                'language': language,
                'source_pair': source_pair,
                'field': field,
                'num_samples': num_samples,
                'num_unique_tokens': stats['num_unique_tokens'],
                'total_vocab_size': stats['total_vocab_size'],
                'coverage_percentage': stats['coverage_percentage']
            })

            print(f"  Unique tokens: {stats['num_unique_tokens']:6d} "
                  f"({stats['coverage_percentage']:.2f}% coverage)")

    # Save results
    if results:
        results_csv = output_dir / f'{model_name}_TAR.csv'
        print(f"\nSaving results to {results_csv}")
        with open(results_csv, 'w', newline='', encoding='utf-8') as f:
            fieldnames = ['model', 'language', 'source_pair', 'field', 'num_samples',
                         'num_unique_tokens', 'total_vocab_size', 'coverage_percentage']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

        print(f"\n{model_name} Summary:")
        print(f"Total languages: {len(results)}")
        avg_coverage = np.mean([r['coverage_percentage'] for r in results])
        print(f"Average TAR: {avg_coverage:.2f}%")
        print(f"Min coverage: {min(r['coverage_percentage'] for r in results):.2f}% ({min(results, key=lambda x: x['coverage_percentage'])['language']})")
        print(f"Max coverage: {max(r['coverage_percentage'] for r in results):.2f}% ({max(results, key=lambda x: x['coverage_percentage'])['language']})")


def main():
    # Set up paths
    mt_outputs_dir = Path('MT_outputs')
    analysis_output_dir = Path('TAR_results')
    analysis_output_dir.mkdir(exist_ok=True)

    print("Vocabulary Coverage Analysis for Reasoning Models")
    print("="*60)
    print(f"MT outputs directory: {mt_outputs_dir}")
    print(f"Analysis output directory: {analysis_output_dir}")
    print(f"\nReasoning models to analyze:")
    for model in REASONING_MODELS.keys():
        print(f"  - {model}")

    # Process each reasoning model
    for model_folder, tokenizer_name in REASONING_MODELS.items():
        model_dir = mt_outputs_dir / model_folder

        if not model_dir.exists():
            print(f"\nWarning: Model directory not found: {model_dir}")
            continue

        try:
            # Load tokenizer
            print(f"\n{'='*60}")
            print(f"Loading tokenizer for {model_folder}")
            print(f"Tokenizer: {tokenizer_name}")
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
            vocab_size = len(tokenizer.get_vocab())
            print(f"Vocabulary size: {vocab_size:,} tokens")

            # Analyze vocabulary coverage
            analyze_model_vocab_coverage(model_dir, model_folder, tokenizer, analysis_output_dir)

        except Exception as e:
            print(f"Error processing {model_folder}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print("\n" + "="*60)
    print("TAR analysis completed!")
    print(f"Results saved to: {analysis_output_dir}")
    print("\nOutput files:")
    print("  - *_TAR.csv: TAR statistics for each language (3000 samples each)")
    print("\nNote: Each language analyzed using exactly 3000 samples for fair comparison.")


if __name__ == '__main__':
    main()
