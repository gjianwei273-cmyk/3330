"""Offline, label-independent replay and event report for frozen d2e616a.

python -m car.benchmark_baseline SESSION --out NEW_DIRECTORY
This never opens a board, display or serial link and never fits a new profile.
"""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import numpy as np
import scipy

from car.practical_fbcca import Decoder, SafeOutput, STALE
from car.intent_gate import IntentGate
from car.event_metrics import analyze, stage

ROOT=Path(__file__).resolve().parents[1]
BASELINE='d2e616a'
PROFILE=ROOT/'car/calibration/intent_occipital_20261129.json'
SOURCES=('car/practical_fbcca.py','car/quality_gate.py','car/guarded_fbcca.py',
         'car/intent_gate.py','car/mains_filter.py','car/stimulus_display.py',
         'car/benchmark_display.py','car/runtime_diagnostics.py','car/run_optimized_fbcca.py',
         'src/ssvep_cca.py','car/calibration/intent_occipital_20261129.json')


def _git(root,*args):
    return subprocess.run(['git','-c',f'safe.directory={Path(root).as_posix()}',*args],
                          cwd=root,check=True,capture_output=True).stdout


def sha(data):return hashlib.sha256(data).hexdigest()


def verify_sources(root=ROOT,paths=SOURCES,read_reference=None):
    result={}
    for path in paths:
        frozen=read_reference(path) if read_reference else _git(root,'show',f'{BASELINE}:{path}')
        current=(Path(root)/path).read_bytes()
        # CRLF checkout normalization is allowed; code/content changes are not.
        if current.replace(b'\r\n',b'\n')!=frozen.replace(b'\r\n',b'\n'):
            raise ValueError(f'controller differs from frozen {BASELINE}: {path}')
        result[path]=dict(working_sha256=sha(current),reference_normalized_sha256=sha(frozen.replace(b'\r\n',b'\n')))
    return result


def check_output(session,out):
    session=Path(session).resolve();out=Path(out).resolve()
    if out.exists() or out==session or out.is_relative_to(session) or session.is_relative_to(out):
        raise ValueError('choose a new output directory outside the source session')


def _quality(data):
    if data is None or not data.shape[1]:return None
    if not np.isfinite(data).all():return dict(finite=False)
    return dict(finite=True,channels=[dict(channel=i+1,ptp_uv=float(np.ptp(row)),
                step_uv=float(np.max(np.abs(np.diff(row)))) if len(row)>1 else 0.,
                centered_abs_uv=float(np.max(np.abs(row-row.mean())))) for i,row in enumerate(data)])


def replay(session,profile=PROFILE,step=.2):
    """Replay actual controller decisions; cue labels enter only the evaluator.

    Filter instrumentation copies actual filter output without filtering twice.
    Compute time is not charged as live latency. No focus/frame/worker pauses are
    invented. Explicit output-watchdog timestamps are inserted for receipt gaps.
    """
    session=Path(session);profile=Path(profile)
    files={name:sha((session/name).read_bytes()) for name in ('samples.csv','events.json','metadata.json')}
    metadata=json.loads((session/'metadata.json').read_text(encoding='utf-8'))
    if (not metadata.get('closed') or metadata.get('stop_reason')!='complete'
            or metadata.get('simulated') or metadata.get('practice')):
        raise ValueError('benchmark requires complete real non-practice archive')
    with (session/'samples.csv').open(encoding='utf-8',newline='') as file:
        raw=list(csv.DictReader(file))
    times=np.array([float(r['sample_s']) for r in raw])
    receipt=np.array([float(r['receipt_s']) for r in raw])
    eeg=np.array([[float(r[f'ch{i}_uv']) for r in raw] for i in range(1,5)])
    if (not len(times) or not np.isfinite(times).all() or not np.isfinite(receipt).all()
            or np.any(np.diff(receipt)<0) or not np.isfinite(step) or step<=0):
        raise ValueError('invalid replay timing')
    decoder=Decoder(metadata['sampling_rate_hz'],window=1.5,eeg_channels=(0,1,2),
                    blink_channel=3,blink_recovery='auto',intent_gate=IntentGate.load(profile))
    output=SafeOutput();rows=[];cursor=0;clean=None
    process=decoder.mains.process
    def traced_process(data):
        nonlocal clean
        result=process(data);clean=result.copy()
        return result
    decoder.mains.process=traced_process
    ticks=list(np.arange(receipt[0]+step,receipt[-1],step))
    ticks.append(float(receipt[-1]))
    for now in ticks:
        # The UI watchdog runs independently of a decoder returning a decision.
        if (output.last_decision_at is not None and output.decision['command']!='STOP'
                and output.last_decision_at+STALE<now-1e-9):
            intended_deadline=output.last_decision_at+STALE
            # A representably later tick avoids (deadline-start)<STALE rounding.
            # This instruments the offline replay; the frozen controller is unchanged.
            deadline=float(np.nextafter(intended_deadline,np.inf))
            output.tick(deadline)
            rows.append(dict(now=deadline,**output.decision,synthetic_watchdog=True,
                             intended_deadline_s=intended_deadline))
        end=int(np.searchsorted(receipt,now,side='right'));clean=None
        block=eeg[:,cursor:end];stamps=times[cursor:end]
        decision=decoder.ingest(block,stamps,float(now))
        if decision is not None:output.publish(decision,float(now))
        output.tick(float(now))
        row=dict(now=float(now),**output.decision,new_samples=end-cursor,
                 clean_window_samples=len(decoder.values),raw_input_quality=_quality(block),
                 filtered_input_quality=_quality(clean))
        if decoder.sample_times:
            row.update(evidence_start_s=float(decoder.sample_times[0]),evidence_end_s=float(decoder.sample_times[-1]))
        rows.append(row);cursor=end
    # Exposure annotations are deliberately read after all decoding is complete.
    exposures=json.loads((session/'events.json').read_text(encoding='utf-8'))['exposures']
    details=dict(session=session.name,source_sha256=files,profile_sha256=sha(profile.read_bytes()),
                 sampling_rate_hz=metadata['sampling_rate_hz'],samples=len(times),observed_until_s=float(receipt[-1]),
                 configuration=dict(eeg_channels=[1,2,3],blink_channel=4,blink_recovery='auto',
                     window_s=1.5,update_s=step,mains_hz=50.,mains_q=20.,frontal_threshold_uv=150.,
                     frontal_release_uv=decoder.blink_monitor.release_threshold,
                     frontal_quiet_s=decoder.blink_monitor.quiet_samples/metadata['sampling_rate_hz'],
                     direction_enter=decoder.gate.enter,direction_exit=decoder.gate.exit,
                     enter_margin=decoder.gate.enter_margin,exit_margin=decoder.gate.exit_margin,
                     confirmations=decoder.gate.confirmations,output_stale_s=STALE),
                 corrected_wiring=['O1','Oz','O2','FPz'],archive_declared_wiring=metadata.get('channel_labels'),
                 archive_display_timing=metadata.get('frame_timing'),
                 label_note='Cue/intended gaze, not eye tracking; not independent-session validation.',
                 replay_note='Offline periodic receipt replay of decoder/output gate; excludes live compute, driver, focus and motor latency.',
                 python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__)
    if files!={name:sha((session/name).read_bytes()) for name in files}:
        raise ValueError('source archive changed during replay')
    return rows,exposures,details


def _number(value):return '—' if value is None else f'{value:.3f}'


STAGE_NAMES=dict(window_recollection='重新收集脑电窗口',occipital_quality='后枕信号质量拒绝',
                 frontal_quality='前额质量保护与等待安静',intent_rejection='中央/无控制意图拒识',
                 direction_confirmation='方向确认等待',direction_transition='方向变化先停车',
                 score_rejection='分数或分差不足',data_fault='数据/时效异常',gross_raw_quality='严重原始幅度异常',other='其他')


def render_markdown(report):
    groups=report['summary'];gaze=groups['gaze'];switch=groups['switch_changes']
    lines=['# d2e616a 三目标逐事件基准','',
        f"固定控制器：`{report['baseline_commit']}`；会话：`{report['provenance']['session']}`。",
        '这是提示标签驱动的离线评价；标签没有进入解码器。不是眼动真值、独立会话或实车验证。','',
        '稳定输出要求连续正确 0.4 秒；GAZE 排除最初 0.75 秒。切换从新提示出现计时，',
        '分别报告稳定段起点、满足 0.4 秒后的确认时点，不能用偶尔正确一次替代。','',
        '| 范围 | 试次 | 稳定获得 / 未获得 | 正确秒 | STOP 秒 | 错向秒 | 未观测秒 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,label in (('gaze','全部 GAZE'),('fit_gaze','拟合块 GAZE（探索）'),
                       ('validation_gaze','第三块 GAZE'),('switch_changes','实际目标切换'),
                       ('switch_initial','切换任务首次进入'),('center','初始/最终中央')):
        g=groups[name]
        lines.append(f"| {label} | {g['trials']} | {g['acquired_trials']} / {g['never_acquired_trials']} | {_number(g['correct_s'])} | {_number(g['stop_s'])} | {_number(g['wrong_s'])} | {_number(g['unknown_s'])} |")
    lines.extend(['','## 持续注视掉线','',
        f"仅在已稳定获得正确输出之后计掉线：共 {gaze['dropouts']} 次，其中 {gaze['unrecovered_dropouts']} 次在该提示结束前没有稳定恢复。",
        f"掉线到稳定恢复起点/提示结束的观察跨度合计 {_number(gaze['dropout_observed_span_s'])} 秒；其中实际非正确输出 {_number(gaze['dropout_noncorrect_s'])} 秒。",
        '跨度可能包含不足 0.4 秒的短暂正确尝试，不能直接当作全部 STOP 时长。初次未获得输出不算掉线。','',
        '仅掉线事件内的停车阶段贡献：','',
        '| 阶段 | 秒 |','|---|---:|'])
    for name,seconds in sorted(gaze['dropout_stop_s_by_stage'].items(),key=lambda p:-p[1]):
        lines.append(f'| {STAGE_NAMES.get(name,name)} | {seconds:.3f} |')
    lines.extend(['',
        '## 切换等待','',
        f"13 段 SWITCH 中首次进入单列，实际相邻目标切换 {switch['trials']} 次。",
        f"成功者稳定段起点延迟：中位 {_number(switch['latency_onset_median_s'])} 秒，P95 {_number(switch['latency_onset_p95_s'])} 秒。",
        f"成功者稳定确认延迟：中位 {_number(switch['latency_confirmed_median_s'])} 秒，P95 {_number(switch['latency_confirmed_p95_s'])} 秒。",
        f"未在提示内稳定完成：{switch['never_acquired_trials']} 次，必须与成功者条件分布一起看。",'',
        '## GAZE 停车时间贡献（互斥软件阶段）','',
        '| 阶段 | 秒 | 占 STOP |','|---|---:|---:|'])
    for name,seconds in sorted(gaze['stop_s_by_stage'].items(),key=lambda p:-p[1]):
        fraction=seconds/gaze['stop_s'] if gaze['stop_s'] else 0.
        lines.append(f'| {STAGE_NAMES.get(name,name)} | {seconds:.3f} | {fraction:.1%} |')
    lines.extend(['','重收窗口按最后一次已记录软件触发归组（时间关联，不是已证明的生理因果）：','',
                  '```json',json.dumps(gaze['recollection_s_by_last_trigger'],ensure_ascii=False,indent=2),'```','',
                  '## 限制与下一步','',
                  '- 所有错误时间均包含过渡期；SWITCH 中保留旧方向单列，不能一概解释为分类器认错。',
                  '- 未知输出覆盖不当作稳定正确；未恢复事件在提示/观察结束处截尾。',
                  '- 旧采集的显示时序及无线/眼动不确定性不会被离线重放修复。',
                  '- 前额和后枕质量拒绝代表阈值规则，不提供 EOG、ECG、肌电或接触故障真值。',
                  '- 下一步按最大的软件时间贡献选择一个受控对照；基线控制器、阈值和校准配置保持固定。','',
                  '文件：`report.json` 为完整统计与逐试次/逐事件；`events.csv` 为事件表；',
                  '`decisions.jsonl` 保留每次输出、质量拒绝及原始/陷波后输入块的质量数值。',''])
    return '\n'.join(lines)


def write_bundle(out,report,rows):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (out/'report.md').write_text(render_markdown(report),encoding='utf-8')
    with (out/'decisions.jsonl').open('w',encoding='utf-8') as stream:
        for row in rows:stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    fields=['event_type','exposure','phase','trial','target','command','start_s','end_s','status',
            'duration_s','observed_span_s','noncorrect_s','recovery_onset_s','recovery_confirmed_s',
            'stable_onset_s','stable_confirmed_s','latency_onset_s','latency_confirmed_s',
            'previous_direction_carryover','previous_target','previous_direction_s']
    with (out/'events.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader()
        for kind,events in report['events'].items():
            for event in events:writer.writerow(dict(event_type=kind,**event))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(argv)
    check_output(args.session,args.out)
    frozen=verify_sources()
    print(f'Replaying frozen {BASELINE} with frontal auto-recovery...',flush=True)
    rows,exposures,details=replay(args.session)
    report=analyze(rows,exposures,observed_until=details['observed_until_s'])
    report.update(schema=1,baseline_commit=_git(ROOT,'rev-parse',BASELINE).decode().strip(),
                  frozen_sources=frozen,provenance=details,
                  analysis_source_sha256={p:sha((ROOT/p).read_bytes()) for p in ('car/benchmark_baseline.py','car/event_metrics.py')},
                  independent_session_validated=False)
    if frozen!=verify_sources():raise ValueError('controller changed during replay')
    write_bundle(args.out,report,rows)
    print(json.dumps(report['summary'],ensure_ascii=False,allow_nan=False),flush=True)
    print(f'Report: {args.out / "report.md"}',flush=True)


if __name__=='__main__':main()
