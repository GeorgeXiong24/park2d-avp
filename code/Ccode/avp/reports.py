"""Portable training histories and user-requested demo reports."""

import csv
import json
from pathlib import Path


def append_history(base, payload, saved):
    base = Path(base)
    record = {key: payload.get(key) for key in ('training_id', 'data_id', 'phase', 'training_device')}
    record.update(epoch=payload.get('reach_epochs') if payload.get('phase') == 'reachability' else payload.get('epoch'),
                  metrics=payload.get('metrics', payload.get('reach_metrics', {})),
                  checkpoint=str(saved), validation_metric=payload.get('validation_metric'))
    path = base.with_name(base.stem + '_history.jsonl')
    needs_separator = False
    if path.is_file() and path.stat().st_size:
        with path.open('rb') as previous:
            previous.seek(-1, 2)
            needs_separator = previous.read(1) != b'\n'
    with path.open('a', encoding='utf-8') as handle:
        if needs_separator:
            handle.write('\n')
        handle.write(json.dumps(record, allow_nan=False) + '\n')


def restore_history(base, resume, context, epoch, phase, progress):
    if not resume:
        return
    import re
    from avp.checkpoints import resolve_checkpoint
    source = resolve_checkpoint(resume)
    stem = re.sub(r'_(?:\d+|best)$', '', source.stem)
    destination = Path(base).with_name(Path(base).stem + '_history.jsonl')
    paths = {source.with_name(stem + '_history.jsonl'), destination}
    records = {}
    for path in sorted(paths):
        if not path.is_file():
            continue
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get('metrics'), dict):
                    continue
                if (row.get('training_id') == context['training_id'] and row.get('data_id') == context['data_id']
                        and row.get('phase') == context['phase'] and row.get('epoch', epoch + 1) <= epoch
                        and row['metrics'].get('epoch') == row.get('epoch')):
                    records[row['epoch']] = row
            except (ValueError, TypeError):
                continue
    if records:
        ordered = [records[key] for key in sorted(records)]
        # Carry the matching lineage forward so several separate resume runs retain earlier curves.
        if not destination.exists():
            temporary = destination.with_name(destination.name + '.tmp')
            try:
                temporary.write_text(''.join(json.dumps(row, allow_nan=False) + '\n' for row in ordered), encoding='utf-8')
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        if progress is not None:
            progress({'kind': 'loss_history', 'phase': phase, 'metrics': [row['metrics'] for row in ordered]})


def export_demo(summary, path):
    """CSV separates vehicle and summary rows; JSON retains the complete report."""
    path = Path(path)
    if path.suffix.lower() not in ('.csv', '.json'):
        raise ValueError('Choose a .csv or .json report file')
    temporary = path.with_name(path.name + '.tmp')
    try:
        if path.suffix.lower() == '.json':
            temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        else:
            fields = ('record_type', 'vehicle', 'bay', 'parked', 'energy_kJ', 'energy_Wh',
                      'processed', 'successes', 'success_rate', 'mean_energy_kJ', 'reason',
                      'attempted_bays', 'planning_s', 'seed', 'mode', 'cars', 'complete', 'environment_id')
            with temporary.open('w', encoding='utf-8-sig', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for row in summary['vehicle_energies']:
                    writer.writerow({'record_type': 'vehicle', 'vehicle': row['ordinal'],
                                     'bay': row['bay_index'] + 1 if row['bay_index'] is not None else '',
                                     'parked': row['success'], 'energy_kJ': row['energy_kJ'],
                                     'energy_Wh': row['energy_Wh'], 'reason': row['reason'],
                                     'attempted_bays': ';'.join(str(index + 1) for index in row.get('attempted_bays', [])),
                                     'planning_s': row.get('planning_s')})
                writer.writerow({'record_type': 'summary', 'energy_kJ': summary['total_energy_kJ'],
                                 'energy_Wh': summary['total_energy_Wh'], 'processed': summary['processed'],
                                 'successes': summary['successes'], 'success_rate': summary['success_rate'],
                                 'mean_energy_kJ': summary['mean_energy_kJ'],
                                 'seed': summary.get('seed'), 'mode': summary.get('mode'), 'cars': summary.get('cars'),
                                 'complete': summary.get('complete', summary['processed'] == summary.get('cars')),
                                 'environment_id': summary.get('environment_id')})
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return str(path)
