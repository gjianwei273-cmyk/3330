"""Collect and analyze labeled SSVEP calibration recordings.

The hardware path uses BrainFlow and pygame only when ``collect`` is run, so
the protocol, simulator, and offline analysis can be tested without a board.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


DEFAULT_FREQUENCIES = (8.0, 11.0, 13.0, 15.0)
CSV_FIELDS = (
    "elapsed_s",
    "phase",
    "trial",
    "target_frequency_hz",
    "luminance",
    "frame_interval_s",
    "eeg_1_uv",
    "eeg_2_uv",
    "eeg_3_uv",
    "eeg_4_uv",
)


@dataclass(frozen=True)
class ProtocolSegment:
    phase: str
    duration_s: float
    trial: int = 0
    target_frequency_hz: float | None = None


@dataclass(frozen=True)
class Recording:
    fieldnames: tuple[str, ...]
    rows: tuple[dict[str, object], ...]


def build_protocol(
    frequencies_hz: Iterable[float] = DEFAULT_FREQUENCIES,
    repeats: int = 5,
    baseline_seconds: float = 10.0,
    rest_seconds: float = 3.0,
    stimulus_seconds: float = 5.0,
    seed: int = 2026,
) -> list[ProtocolSegment]:
    """Build a block-randomized baseline/rest/stimulus protocol."""

    frequencies = tuple(float(value) for value in frequencies_hz)
    if not frequencies or any(not math.isfinite(value) or value <= 0 for value in frequencies):
        raise ValueError("frequency values must be finite and positive")
    if len(set(frequencies)) != len(frequencies):
        raise ValueError("frequency values must be unique")
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    if baseline_seconds <= 0 or rest_seconds <= 0 or stimulus_seconds <= 0:
        raise ValueError("protocol durations must be positive")

    generator = random.Random(seed)
    segments = [ProtocolSegment("baseline", float(baseline_seconds))]
    trial = 0
    for _ in range(repeats):
        block = list(frequencies)
        generator.shuffle(block)
        for frequency in block:
            trial += 1
            segments.append(ProtocolSegment("rest", float(rest_seconds), trial))
            segments.append(
                ProtocolSegment("stimulus", float(stimulus_seconds), trial, frequency)
            )
    return segments


def _frequency_text(value: float) -> str:
    return f"{value:g}"


def connection_error_guidance(board_id: int, error: object) -> str:
    """Turn a BrainFlow connection failure into backend-specific next steps."""

    detail = str(error)
    if board_id == 46:
        return (
            f"Ganglion 原生蓝牙连接失败：{detail}\n"
            "请开启 Windows 蓝牙、打开 Ganglion 电源并关闭占用设备的程序，然后使用 "
            "--board-id 46 重试。"
        )
    if board_id == 1:
        return (
            f"Ganglion BLED112 连接失败：{detail}\n"
            "请重新插拔 BLED112，确认 COM 端口可用并关闭串口监视器/OpenBCI GUI；"
            "如已知设备地址，请同时传入 --mac-address。"
        )
    return f"BrainFlow board {board_id} 连接失败：{detail}"


def generate_synthetic_recording(
    protocol: Sequence[ProtocolSegment],
    sampling_rate_hz: float = 200.0,
    seed: int = 1,
    flat_channels: Iterable[int] = (),
) -> Recording:
    """Generate a repeatable labeled recording for workflow validation."""

    if sampling_rate_hz <= 0:
        raise ValueError("sampling_rate_hz must be positive")
    flat = set(int(channel) for channel in flat_channels)
    if any(channel not in (1, 2, 3, 4) for channel in flat):
        raise ValueError("flat channel numbers must be between 1 and 4")

    rng = np.random.default_rng(seed)
    channel_amplitudes = (12.0, 9.0, 14.0, 8.0)
    rows: list[dict[str, object]] = []
    elapsed_offset = 0.0
    frame_interval_s = 1.0 / 60.0
    for segment in protocol:
        sample_count = int(round(segment.duration_s * sampling_rate_hz))
        local_time = np.arange(sample_count, dtype=float) / sampling_rate_hz
        frequency = segment.target_frequency_hz
        for sample_index, local_elapsed in enumerate(local_time):
            elapsed = elapsed_offset + float(local_elapsed)
            if segment.phase == "stimulus" and frequency is not None:
                luminance = 0.5 * (1.0 + math.sin(2.0 * math.pi * frequency * local_elapsed))
            else:
                luminance = 0.5
            row: dict[str, object] = {
                "elapsed_s": elapsed,
                "phase": segment.phase,
                "trial": segment.trial,
                "target_frequency_hz": "" if frequency is None else frequency,
                "luminance": luminance,
                "frame_interval_s": frame_interval_s,
            }
            for channel, amplitude in enumerate(channel_amplitudes, start=1):
                if channel in flat:
                    value = 0.0
                else:
                    value = rng.normal(0.0, 1.4) + 0.8 * math.sin(2.0 * math.pi * 50.0 * elapsed)
                    if segment.phase == "stimulus" and frequency is not None:
                        phase = 0.35 * (channel - 1)
                        value += amplitude * math.sin(2.0 * math.pi * frequency * local_elapsed + phase)
                        value += 0.3 * amplitude * math.sin(
                            4.0 * math.pi * frequency * local_elapsed + phase / 2.0
                        )
                row[f"eeg_{channel}_uv"] = float(value)
            rows.append(row)
        elapsed_offset += segment.duration_s
    return Recording(CSV_FIELDS, tuple(rows))


def write_recording_csv(path: str | Path, recording: Recording) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=recording.fieldnames)
        writer.writeheader()
        writer.writerows(recording.rows)


def load_recording_csv(path: str | Path) -> Recording:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = tuple(reader.fieldnames or ())
        missing = [field for field in CSV_FIELDS if field not in fieldnames]
        if missing:
            raise ValueError(f"recording CSV is missing columns: {', '.join(missing)}")
        rows: list[dict[str, object]] = []
        for raw in reader:
            row: dict[str, object] = {"phase": raw["phase"]}
            row["trial"] = int(raw["trial"])
            for field in CSV_FIELDS:
                if field in ("phase", "trial"):
                    continue
                value = raw[field]
                row[field] = "" if field == "target_frequency_hz" and value == "" else float(value)
            rows.append(row)
    if not rows:
        raise ValueError("recording CSV has no samples")
    return Recording(fieldnames, tuple(rows))


def _reference_score(signals: np.ndarray, sampling_rate_hz: float, frequency_hz: float) -> float:
    sample_count = signals.shape[1]
    time_s = np.arange(sample_count, dtype=float) / sampling_rate_hz
    centered = signals - np.mean(signals, axis=1, keepdims=True)
    scales = np.std(centered, axis=1)
    valid = scales > np.finfo(float).eps
    if not np.any(valid):
        return 0.0
    normalized = centered[valid] / scales[valid, None]
    scores = []
    for harmonic in (1, 2, 3):
        sine = np.sin(2.0 * np.pi * harmonic * frequency_hz * time_s)
        cosine = np.cos(2.0 * np.pi * harmonic * frequency_hz * time_s)
        sine /= np.linalg.norm(sine)
        cosine /= np.linalg.norm(cosine)
        correlations_sine = normalized @ sine / math.sqrt(sample_count)
        correlations_cosine = normalized @ cosine / math.sqrt(sample_count)
        scores.append(float(np.max(correlations_sine**2 + correlations_cosine**2)))
    return sum(score / harmonic for harmonic, score in enumerate(scores, start=1))


def _snr_db(signals: np.ndarray, sampling_rate_hz: float, frequency_hz: float) -> float:
    sample_count = signals.shape[1]
    window = np.hanning(sample_count)
    spectrum = np.abs(np.fft.rfft(signals * window, axis=1)) ** 2
    bins = np.fft.rfftfreq(sample_count, d=1.0 / sampling_rate_hz)
    target_index = int(np.argmin(np.abs(bins - frequency_hz)))
    low = max(1, target_index - 5)
    high = min(spectrum.shape[1], target_index + 6)
    noise_indices = [index for index in range(low, high) if abs(index - target_index) > 1]
    if not noise_indices:
        return 0.0
    signal_power = float(np.mean(spectrum[:, target_index]))
    noise_power = float(np.mean(spectrum[:, noise_indices]))
    return 10.0 * math.log10(max(signal_power, 1e-12) / max(noise_power, 1e-12))


def _rendered_frequency_hz(
    luminance: np.ndarray, sampling_rate_hz: float, expected_frequency_hz: float
) -> float:
    centered = luminance - np.mean(luminance)
    spectrum = np.abs(np.fft.rfft(centered * np.hanning(centered.size))) ** 2
    bins = np.fft.rfftfreq(centered.size, d=1.0 / sampling_rate_hz)
    candidates = np.where(np.abs(bins - expected_frequency_hz) <= 2.0)[0]
    if candidates.size == 0 or float(np.max(spectrum[candidates])) <= 0:
        return 0.0
    return float(bins[candidates[int(np.argmax(spectrum[candidates]))]])


def _line_noise_50hz_db(signal_uv: np.ndarray, sampling_rate_hz: float) -> float:
    if sampling_rate_hz <= 105.0 or signal_uv.size < 20:
        return 0.0
    centered = signal_uv - np.mean(signal_uv)
    spectrum = np.abs(np.fft.rfft(centered * np.hanning(centered.size))) ** 2
    bins = np.fft.rfftfreq(centered.size, d=1.0 / sampling_rate_hz)
    target_index = int(np.argmin(np.abs(bins - 50.0)))
    neighborhood = np.where((bins >= 45.0) & (bins <= 55.0) & (np.abs(bins - 50.0) >= 1.0))[0]
    if neighborhood.size == 0:
        return 0.0
    noise_floor = float(np.median(spectrum[neighborhood]))
    return 10.0 * math.log10(max(float(spectrum[target_index]), 1e-12) / max(noise_floor, 1e-12))


def analyze_recording(recording: Recording) -> dict[str, object]:
    """Measure signal quality and classify each labeled stimulus trial."""

    if not recording.rows:
        raise ValueError("recording has no samples")
    times = np.asarray([float(row["elapsed_s"]) for row in recording.rows])
    positive_steps = np.diff(times)
    positive_steps = positive_steps[positive_steps > 0]
    if positive_steps.size == 0:
        raise ValueError("recording timestamps do not advance")
    sampling_rate_hz = 1.0 / float(np.median(positive_steps))
    channels = np.asarray(
        [[float(row[f"eeg_{channel}_uv"]) for row in recording.rows] for channel in range(1, 5)]
    )
    if not np.all(np.isfinite(channels)):
        raise ValueError("EEG samples must be finite")

    channel_std_uv = [float(value) for value in np.std(channels, axis=1)]
    flat_channels = [index + 1 for index, value in enumerate(channel_std_uv) if value < 0.5]
    frequencies = sorted(
        {
            float(row["target_frequency_hz"])
            for row in recording.rows
            if row["phase"] == "stimulus" and row["target_frequency_hz"] != ""
        }
    )
    if not frequencies:
        raise ValueError("recording contains no labeled stimulus samples")

    trials: dict[int, list[int]] = {}
    for index, row in enumerate(recording.rows):
        if row["phase"] == "stimulus":
            trials.setdefault(int(row["trial"]), []).append(index)

    confusion = {
        _frequency_text(actual): {_frequency_text(predicted): 0 for predicted in frequencies}
        for actual in frequencies
    }
    snr_values = {frequency: [] for frequency in frequencies}
    rendered_values = {frequency: [] for frequency in frequencies}
    trial_results = []
    for trial, indices in sorted(trials.items()):
        actual = float(recording.rows[indices[0]]["target_frequency_hz"])
        trial_signals = channels[:, indices]
        scores = {
            frequency: _reference_score(trial_signals, sampling_rate_hz, frequency)
            for frequency in frequencies
        }
        predicted = max(scores, key=scores.get)
        confusion[_frequency_text(actual)][_frequency_text(predicted)] += 1
        snr = _snr_db(trial_signals, sampling_rate_hz, actual)
        snr_values[actual].append(snr)
        trial_luminance = np.asarray([float(recording.rows[index]["luminance"]) for index in indices])
        rendered = _rendered_frequency_hz(trial_luminance, sampling_rate_hz, actual)
        rendered_values[actual].append(rendered)
        trial_results.append(
            {
                "trial": trial,
                "actual_hz": actual,
                "predicted_hz": predicted,
                "correct": predicted == actual,
                "snr_db": snr,
                "rendered_frequency_hz": rendered,
                "scores": {_frequency_text(key): value for key, value in scores.items()},
            }
        )

    correct = sum(bool(result["correct"]) for result in trial_results)
    accuracy = correct / len(trial_results)
    frequency_snr_db = {
        _frequency_text(frequency): float(np.mean(values)) for frequency, values in snr_values.items()
    }
    rendered_frequency_hz = {
        _frequency_text(frequency): float(np.mean(values))
        for frequency, values in rendered_values.items()
    }
    baseline_indices = [
        index for index, row in enumerate(recording.rows) if row["phase"] == "baseline"
    ]
    line_noise_source = channels[:, baseline_indices] if baseline_indices else channels
    line_noise_50hz_db = [
        _line_noise_50hz_db(line_noise_source[channel], sampling_rate_hz) for channel in range(4)
    ]
    frame_intervals = np.asarray(
        [float(row["frame_interval_s"]) for row in recording.rows if float(row["frame_interval_s"]) > 0]
    )
    median_frame_interval = float(np.median(frame_intervals)) if frame_intervals.size else 0.0
    estimated_refresh_hz = 1.0 / median_frame_interval if median_frame_interval else 0.0

    recommendations: list[str] = []
    if flat_channels:
        joined = ", ".join(str(channel) for channel in flat_channels)
        recommendations.append(f"通道 {joined} 振幅过低，请检查电极接触、参考电极和接线。")
    weak_frequencies = [key for key, value in frequency_snr_db.items() if value < 3.0]
    if weak_frequencies:
        recommendations.append(
            f"频率 {', '.join(weak_frequencies)} Hz 的频谱信噪比较低，请检查枕区电极位置和刺激可见性。"
        )
    if accuracy < 0.75:
        recommendations.append("离线识别准确率低于 75%，应先改善信号质量，再调整窗口、滤波和阈值。")
    noisy_channels = [index + 1 for index, value in enumerate(line_noise_50hz_db) if value > 15.0]
    if noisy_channels:
        joined = ", ".join(str(channel) for channel in noisy_channels)
        recommendations.append(f"通道 {joined} 的 50 Hz 工频干扰明显，请检查参考电极和电源环境。")
    if estimated_refresh_hz and estimated_refresh_hz < 50.0:
        recommendations.append("记录到的显示刷新率低于 50 Hz，刺激频率可能不稳定。")
    if not recommendations:
        recommendations.append("模拟或实测信号质量良好，可使用该数据继续优化在线识别参数。")

    return {
        "sampling_rate_hz": sampling_rate_hz,
        "estimated_refresh_hz": estimated_refresh_hz,
        "sample_count": len(recording.rows),
        "trial_count": len(trial_results),
        "accuracy": accuracy,
        "channel_std_uv": channel_std_uv,
        "flat_channels": flat_channels,
        "frequency_snr_db": frequency_snr_db,
        "rendered_frequency_hz": rendered_frequency_hz,
        "line_noise_50hz_db": line_noise_50hz_db,
        "confusion_matrix": confusion,
        "trials": trial_results,
        "recommendations": recommendations,
    }


def _append_board_samples(
    rows: list[dict[str, object]],
    board_data: np.ndarray,
    eeg_channels: Sequence[int],
    segment: ProtocolSegment,
    elapsed_s: float,
    luminance: float,
    frame_interval_s: float,
    sampling_rate_hz: float,
) -> None:
    sample_count = board_data.shape[1]
    for sample_index in range(sample_count):
        sample_elapsed = elapsed_s - (sample_count - 1 - sample_index) / sampling_rate_hz
        row: dict[str, object] = {
            "elapsed_s": max(0.0, sample_elapsed),
            "phase": segment.phase,
            "trial": segment.trial,
            "target_frequency_hz": (
                "" if segment.target_frequency_hz is None else segment.target_frequency_hz
            ),
            "luminance": luminance,
            "frame_interval_s": frame_interval_s,
        }
        for channel_number in range(4):
            row[f"eeg_{channel_number + 1}_uv"] = float(
                board_data[eeg_channels[channel_number], sample_index]
            )
        rows.append(row)


def collect_recording(args: argparse.Namespace) -> Path:
    """Run the fullscreen protocol and collect four BrainFlow EEG channels."""

    import pygame
    from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
    from brainflow.exit_codes import BrainFlowError

    protocol = build_protocol(
        args.frequencies,
        args.repeats,
        args.baseline_seconds,
        args.rest_seconds,
        args.stimulus_seconds,
        args.seed,
    )
    params = BrainFlowInputParams()
    params.serial_port = args.serial_port
    if args.mac_address:
        params.mac_address = args.mac_address
    board_id = BoardIds.GANGLION_BOARD.value if args.board_id is None else args.board_id
    board = BoardShim(board_id, params)
    sampling_rate_hz = float(BoardShim.get_sampling_rate(board_id))
    eeg_channels = BoardShim.get_eeg_channels(board_id)[:4]
    if len(eeg_channels) < 4:
        raise RuntimeError("selected board exposes fewer than four EEG channels")

    rows: list[dict[str, object]] = []
    prepared = False
    streaming = False
    aborted = False
    current_segment: ProtocolSegment | None = None
    session_start = time.perf_counter()
    previous_frame = session_start
    try:
        print(f"Connecting to BrainFlow board {board_id} on {args.serial_port}...")
        try:
            board.prepare_session()
        except BrainFlowError as error:
            raise RuntimeError(connection_error_guidance(board_id, error)) from error
        prepared = True
        try:
            board.start_stream()
        except BrainFlowError as error:
            raise RuntimeError(connection_error_guidance(board_id, error)) from error
        streaming = True
        time.sleep(2.0)
        board.get_board_data()

        pygame.init()
        display_flags = pygame.DOUBLEBUF | pygame.HWSURFACE
        if not args.windowed:
            display_flags |= pygame.FULLSCREEN
        screen = pygame.display.set_mode(
            (1000, 700) if args.windowed else (0, 0), display_flags
        )
        pygame.display.set_caption("SSVEP calibration")
        font = pygame.font.Font(None, 54)
        small_font = pygame.font.Font(None, 34)
        clock = pygame.time.Clock()
        session_start = time.perf_counter()
        previous_frame = session_start

        total_trials = sum(segment.phase == "stimulus" for segment in protocol)
        for segment in protocol:
            current_segment = segment
            segment_start = time.perf_counter()
            while time.perf_counter() - segment_start < segment.duration_s:
                now = time.perf_counter()
                frame_interval = now - previous_frame
                previous_frame = now
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                    ):
                        aborted = True
                if aborted:
                    break

                local_elapsed = now - segment_start
                screen.fill((18, 18, 18))
                if segment.phase == "stimulus" and segment.target_frequency_hz is not None:
                    luminance = 0.5 * (
                        1.0
                        + math.sin(
                            2.0 * math.pi * segment.target_frequency_hz * local_elapsed
                        )
                    )
                    value = int(round(255.0 * luminance))
                    size = min(screen.get_width(), screen.get_height()) // 2
                    rectangle = pygame.Rect(0, 0, size, size)
                    rectangle.center = screen.get_rect().center
                    pygame.draw.rect(screen, (value, value, value), rectangle)
                    title = f"注视方块  {segment.target_frequency_hz:g} Hz"
                elif segment.phase == "baseline":
                    luminance = 0.5
                    title = "静息基线：看中央十字，保持放松"
                else:
                    luminance = 0.5
                    title = "休息：眨眼并准备下一次刺激"
                remaining = max(0.0, segment.duration_s - local_elapsed)
                title_surface = font.render(title, True, (230, 230, 230))
                screen.blit(title_surface, (screen.get_width() // 2 - title_surface.get_width() // 2, 45))
                status = f"trial {segment.trial}/{total_trials}   remaining {remaining:0.1f}s   ESC: stop"
                status_surface = small_font.render(status, True, (170, 170, 170))
                screen.blit(
                    status_surface,
                    (screen.get_width() // 2 - status_surface.get_width() // 2, screen.get_height() - 70),
                )
                pygame.display.flip()

                board_data = board.get_board_data()
                if board_data.shape[1]:
                    _append_board_samples(
                        rows,
                        board_data,
                        eeg_channels,
                        segment,
                        now - session_start,
                        luminance,
                        frame_interval,
                        sampling_rate_hz,
                    )
                clock.tick(args.max_fps)
            if aborted:
                break
    finally:
        remaining_data = np.empty((0, 0))
        if streaming:
            remaining_data = board.get_board_data()
            board.stop_stream()
        if prepared:
            if remaining_data.shape[1] and current_segment is not None:
                _append_board_samples(
                    rows,
                    remaining_data,
                    eeg_channels,
                    current_segment,
                    time.perf_counter() - session_start,
                    0.5,
                    1.0 / args.max_fps,
                    sampling_rate_hz,
                )
            board.release_session()
        pygame.quit()

    if not rows:
        raise RuntimeError("the board returned no EEG samples")
    output_path = Path(args.output)
    write_recording_csv(output_path, Recording(CSV_FIELDS, tuple(rows)))
    metadata = {
        "created_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "board_id": board_id,
        "serial_port": args.serial_port,
        "sampling_rate_hz": sampling_rate_hz,
        "aborted": aborted,
        "protocol": [asdict(segment) for segment in protocol],
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return output_path


def _add_protocol_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--frequencies", type=float, nargs="+", default=list(DEFAULT_FREQUENCIES))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--baseline-seconds", type=float, default=10.0)
    parser.add_argument("--rest-seconds", type=float, default=3.0)
    parser.add_argument("--stimulus-seconds", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=2026)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect and analyze SSVEP calibration data")
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect = subparsers.add_parser("collect", help="collect four-channel EEG with visual stimuli")
    collect.add_argument("--output", required=True)
    collect.add_argument("--serial-port", default="COM6")
    collect.add_argument("--mac-address", default="")
    collect.add_argument("--board-id", type=int)
    collect.add_argument("--max-fps", type=int, default=120)
    collect.add_argument("--windowed", action="store_true")
    _add_protocol_arguments(collect)

    simulate = subparsers.add_parser("simulate", help="create a synthetic labeled recording")
    simulate.add_argument("--output", required=True)
    simulate.add_argument("--sampling-rate", type=float, default=200.0)
    _add_protocol_arguments(simulate)

    analyze = subparsers.add_parser("analyze", help="analyze a calibration CSV")
    analyze.add_argument("recording")
    analyze.add_argument("--report")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    if args.command == "collect":
        try:
            output = collect_recording(args)
        except RuntimeError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 2
        print(json.dumps({"output": str(output)}, ensure_ascii=False))
        return 0
    if args.command == "simulate":
        protocol = build_protocol(
            args.frequencies,
            args.repeats,
            args.baseline_seconds,
            args.rest_seconds,
            args.stimulus_seconds,
            args.seed,
        )
        recording = generate_synthetic_recording(protocol, args.sampling_rate, args.seed)
        write_recording_csv(args.output, recording)
        print(json.dumps({"output": str(args.output), "samples": len(recording.rows)}))
        return 0
    recording = load_recording_csv(args.recording)
    report = analyze_recording(recording)
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        Path(args.report).write_text(output, encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
