"""Write best/latest endpoint summaries for the public repository."""
import json
from pathlib import Path
from data_pipeline import atomic_json
from evaluation_metrics import TASKS, PROXY_METRICS


def write_report(directory):
    directory=Path(directory)
    reports={name:json.loads((directory/f'{name}_exploratory.json').read_text())
             for name in ('best','latest')}
    result={'checkpoints':reports,'missing_metrics':['sPRO','P-AUC','AUPRO'],
            'selection':'Training-time registered cheap proxy selects best; latest is the fixed final epoch.',
            'scope':'DINOtxt component-conditioned CRN/SRN/SMD; logical=0.5*calibrated(CRN)+0.5*calibrated(SMD), structural=SRN.',
           'baseline_comparison':'not computed by this endpoint report; use matched formal evaluation.'}
    lines=['# Shared-scene exploratory results','',result['selection'],
           '','本结果是当前模型自身 best/latest 的探索指标，不构成与 baseline 的匹配对照；sPRO/P-AUC/AUPRO 未计算。','',
           '|checkpoint|epoch|category|Log-iAUC|Str-iAUC|mean-iAUC|','|---|---:|---|---:|---:|---:|']
    for name,r in reports.items():
        for category,values in [*r['categories'].items(),('macro',r['macro'])]:
            lines.append('|'+ '|'.join([name,str(r['epoch']),category,
                *(f'{values[m]:.10f}' for m in ('Log-iAUC','Str-iAUC','mean-iAUC'))])+'|')
        lines += ['',f'{name} calibration/timing: `{json.dumps({k:r[k] for k in ("calibration","calibration_seconds","timing")},ensure_ascii=False)}`','']
        lines += ['|category|task|I-AUC|I-AP|I-F1-max|P-AP|P-F1-max|',
                  '|---|---|---:|---:|---:|---:|---:|']
        for category,values in [*r['categories'].items(),('macro',r['macro'])]:
            for task in TASKS:
                lines.append('|'+ '|'.join([category,task,
                    *(f'{values[task][metric]:.10f}' for metric in ('I-AUC',*PROXY_METRICS))])+'|')
        lines.append('')
    atomic_json(directory/'RESULT.json',result)
    temporary=directory/'.RESULT.md.tmp'
    temporary.write_text('\n'.join(lines)+'\n')
    temporary.replace(directory/'RESULT.md')
    return result


def write_formal_report(directory):
    directory=Path(directory)
    reports={name:json.loads((directory/f'{name}_formal.json').read_text()) for name in ('best','latest')}
    lines=['# DINOtxt component-conditioned shared-scene formal sPRO evaluation',
           '','Both checkpoints are reported; no checkpoint reselection. Calibration uses pooled normal validation only.','',
           '|checkpoint|epoch|category|Log-sPRO|Str-sPRO|mean-sPRO|Log-P-AUC|Str-P-AUC|Log-AUPRO|Str-AUPRO|',
           '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,report in reports.items():
        for category,values in [*report['categories'].items(),('macro',report['macro'])]:
            la=values['logical_anomalies'];sa=values['structural_anomalies']
            lines.append('|'+ '|'.join([name,str(report['epoch']),category,
                *(f'{values[k]:.10f}' for k in ('Log-sPRO','Str-sPRO','mean-sPRO')),
                f"{la['P-AUC']:.10f}",f"{sa['P-AUC']:.10f}",f"{la['AUPRO']:.10f}",f"{sa['AUPRO']:.10f}"])+'|')
        lines.append('')
    (directory/'FORMAL_SPRO.md').write_text('\n'.join(lines)+'\n')
    return reports
