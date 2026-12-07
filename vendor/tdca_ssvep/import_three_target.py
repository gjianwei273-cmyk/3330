"""Convert a closed three_target archive without touching its source files.

One stable, target-cycle-aligned window per exposure. GAZE and SWITCH are
exported separately so later switching trials can be held out of training.
Alignment uses the archive's estimated sample_s clock, not optical onset.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .acquisition import reject_prep, reject_reason
from .dataset import save_dataset


FREQUENCIES = [7., 8., 9.]


def convert_recording(source, out, *, phase='GAZE', win_time=3., settling=.75):
    source, out = Path(source), Path(out)
    report_path = out.with_suffix('.json')
    if out.suffix.lower() != '.npz':
        raise ValueError('输出必须为 .npz')
    if out.exists() or report_path.exists():
        raise FileExistsError(f'输出已存在，请另选文件名：{out}')
    if phase not in ('GAZE', 'SWITCH') or not math.isfinite(win_time) or win_time <= 0:
        raise ValueError('仅支持 GAZE/SWITCH，窗长必须大于零')
    if not math.isfinite(settling) or settling < .75:
        raise ValueError('稳定等待至少为 0.75 秒')
    metadata = json.loads((source / 'metadata.json').read_text(encoding='utf-8'))
    if metadata.get('simulated') is not False or metadata.get('practice') is not False:
        raise ValueError('只转换真实采集，拒绝模拟/演练记录')
    if not metadata.get('closed') or metadata.get('acquisition_error'):
        raise ValueError('采集尚未正常关闭或存在采集错误')
    mapping = metadata.get('directions_hz', {})
    if set(mapping) != {'UP', 'LEFT', 'RIGHT'} or sorted(mapping.values()) != FREQUENCIES:
        raise ValueError('需要明确的三方向 7/8/9 Hz 映射')
    fs = float(metadata['sampling_rate_hz'])
    if not math.isfinite(fs) or fs <= 100:
        raise ValueError('采样率须支持 50 Hz 陷波和 6–45 Hz 带通')
    n = int(round(win_time * fs))
    if n < 32:
        raise ValueError('窗长太短，不能可靠滤波')
    events = json.loads((source / 'events.json').read_text(encoding='utf-8'))['exposures']
    grouped = defaultdict(list)
    with (source / 'labeled_samples.csv').open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            grouped[int(row['exposure'])].append(row)

    X, y, trials, excluded = [], [], [], []
    seen_trials = set()
    for exposure_id, event in enumerate(events):
        if event['phase'] != phase:
            continue
        ident = dict(exposure=exposure_id, trial=event['trial'], block=event['block'],
                     source_target=event['target'])

        def reject(reason):
            excluded.append(dict(**ident, reason=reason))

        if not event['valid'] or event.get('end_s') is None:
            reject('无效或未完成的刺激段')
            continue
        freq = float(mapping[event['target']])
        start, end = float(event['start_s']), float(event['end_s'])
        # The renderer used sin(2*pi*f*sample_s), continuously across trials.
        desired_start = math.ceil((start + settling) * freq - 1e-9) / freq
        rows = grouped.get(exposure_id, [])
        times = np.array([float(r['sample_s']) for r in rows])
        if len(times) < n or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            reject('采样时间无效、倒退或样本不足')
            continue
        i = int(np.argmin(abs(times - desired_start)))
        # Do not cross exposure/label boundaries or pad short trials.
        selected, t = rows[i:i+n], times[i:i+n]
        if (len(selected) != n or abs(t[0] - desired_start) > .6/fs
                or t[0] < start + settling - .6/fs or t[-1] >= end):
            reject('稳定段不足一个完整窗口')
            continue
        if np.any(np.diff(t) > 1.5/fs) or abs((t[-1] - t[0]) - (n-1)/fs) > .05:
            reject('窗口内采样间断或时钟偏差过大')
            continue
        if any(r['valid'] != 'True' or r['stable'] != 'True'
               or r['phase'] != phase or r['label'] != event['target']
               or int(r['block']) != event['block'] or int(r['trial']) != event['trial']
               for r in selected):
            reject('窗口包含无效、不稳定或不同标签的样本')
            continue
        x = np.array([[float(r[f'ch{c}_uv']) for r in selected] for c in range(1, 5)])
        if not np.isfinite(x).all():
            reject('非有限信号值')
            continue
        reason = reject_reason(reject_prep(x[:3], fs, notch_hz=50.))
        if reason:
            reject(reason)
            continue
        trial_key = (event['block'], event['trial'])
        if trial_key in seen_trials:
            reject('同一试次已导出，禁止重复增加训练数量')
            continue
        seen_trials.add(trial_key)
        X.append(x)
        y.append(FREQUENCIES.index(freq))
        trials.append(dict(**ident, freq=freq, phase=phase, sample_start_s=float(t[0]),
                           sample_end_s=float(t[-1]), target_cycle_error=float(t[0]*freq-round(t[0]*freq))))
    report = dict(source=str(source.resolve()), phase=phase,
                  kept_per_frequency=np.bincount(y, minlength=3).tolist(),
                  n_kept=len(X), excluded=excluded)
    if not X:
        raise ValueError(f'没有可用的完整试次：{excluded}')
    transfer_notes = [
        '按频率标注：源程序 UP=7、LEFT=8、RIGHT=9；工具箱 LEFT=7、UP=8、RIGHT=9。',
        '布局和注视方向不同，离线准确率不能保证迁移到工具箱在线刺激的效果。',
        '目标周期对齐依赖估计采样时钟；未测量无线延迟、光学刺激相位或真实注视。',
        'stable 仅表示提示后的稳定等待；幅度筛选不保证信号无伪迹。',
        '四路原始波形保留；幅度筛选只检查 CH1–CH3。用于四路模型时须另查 CH4。',
        'GAZE 和 SWITCH 必须分开；同次采集的后段测试不能替代独立会话验证。',
    ]
    hashes = {name: hashlib.sha256((source/name).read_bytes()).hexdigest()
              for name in ('metadata.json', 'events.json', 'labeled_samples.csv')}
    meta = dict(fs=fs, freqs=FREQUENCIES, eeg_channels=[0, 1, 2, 3],
                win_time=n/fs, source='three_target_import', source_directory=str(source.resolve()),
                source_sha256=hashes, session=source.name, phase=phase,
                source_directions_hz=mapping, source_channel_labels=metadata.get('channel_labels'),
                source_channel_order_verified=metadata.get('channel_order_verified', False),
                source_frame_timing=metadata.get('frame_timing'), transfer_notes=transfer_notes,
                phase_alignment='estimated_sample_clock_target_cycle', settling=settling,
                quality_channels=[0, 1, 2], reject_uv=100., reject_p2p=150.,
                trials=trials, conversion_report=report)
    save_dataset(out, np.asarray(X), np.asarray(y), meta)
    report_path.write_text(json.dumps(dict(**report, transfer_notes=transfer_notes),
                                      ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description='导入真实 three_target 连续记录，保留原文件')
    ap.add_argument('--source', required=True, help='含 metadata/events/labeled_samples 的会话目录')
    ap.add_argument('--out', required=True)
    ap.add_argument('--phase', choices=['GAZE', 'SWITCH'], default='GAZE')
    ap.add_argument('--win-time', type=float, default=3.)
    args = ap.parse_args(argv)
    report = convert_recording(args.source, args.out, phase=args.phase, win_time=args.win_time)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
