"""Verify that the submitted figure inputs and recorded sources match the run archive."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / 'experiments'
RESULTS = EXPERIMENTS / 'results'
FIGURE_DATA = ROOT / 'figure_data'


def require(condition, description):
    if not condition:
        raise ValueError(description)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare_csv(expected, observed):
    pd.testing.assert_frame_equal(
        pd.read_csv(expected), observed.reset_index(drop=True),
        check_exact=False, rtol=1e-12, atol=1e-14,
    )


def verify_sources():
    provenance = read_json(EXPERIMENTS / 'analysis/PROVENANCE_AUDIT.json')
    unarchived = []
    for entry in provenance:
        source = entry['matching_source']
        if source is None:
            unarchived.append(entry['campaign'])
        else:
            require(sha256(EXPERIMENTS / source) == entry['sha256'], source)
    print(f'{len(provenance) - len(unarchived)} campaign source hashes matched.')
    print(f'Historical campaigns with an unfrozen source: {", ".join(unarchived)}.')

    protocol = read_json(ROOT / 'pilot/config/protocol.json')
    protocol_bytes = json.dumps(protocol, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    pilot_data = EXPERIMENTS / 'data/original_gpu_pilot'
    for backend in ('hf', 'tiny'):
        manifest = read_json(pilot_data / f'{backend}__manifest.json')
        require(hashlib.sha256(protocol_bytes).hexdigest() == manifest['protocol_hash'], backend)
        for name, digest in manifest['source_hashes'].items():
            require(sha256(ROOT / 'pilot/autophagy' / name) == digest, name)
            require(sha256(pilot_data / 'source' / name) == digest, name)
    print('Both GPU pilot manifests match the included protocol and source files.')


def verify_figure_inputs():
    for path in FIGURE_DATA.glob('*_config.json'):
        campaign = path.name.removesuffix('_config.json')
        require(read_json(path) == read_json(RESULTS / campaign / 'config.json'), campaign)

    contextual = pd.read_csv(RESULTS / 'contextual_controls_confirmation/trajectories.csv')
    compare_csv(FIGURE_DATA / 'controlled_final.csv', contextual.loc[contextual.generation == 18])
    compare_csv(FIGURE_DATA / 'smollm_trajectories.csv', pd.read_csv(RESULTS / 'smollm_confirmation/trajectories.csv'))

    audit = pd.read_csv(RESULTS / 'escrow_original_gpu_pilot/per_seed.csv')
    selected = audit.loc[(audit.backend == 'hf') & (audit.split == 'train_contexts') & (audit.method == 'repeated_filter')]
    compare_csv(FIGURE_DATA / 'sequence_audit.csv', selected)
    print('Four configurations and the seed-level data for Figures 3–5 match.')


def verify_contrasts(analysis_path):
    contrasts = pd.read_csv(analysis_path)
    compare_csv(FIGURE_DATA / 'paired_contrasts.csv', contrasts)
    print(f'All {len(contrasts)} archived paired contrasts match.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paired-contrasts', type=Path, default=EXPERIMENTS / 'analysis/paired_contrasts.csv',
                        help='Compare a newly generated contrast file against the submitted snapshot.')
    args = parser.parse_args()
    verify_sources()
    verify_figure_inputs()
    verify_contrasts(args.paired_contrasts)


if __name__ == '__main__':
    main()
