"""Expose per-channel rejection and recovery progress without changing decisions."""


def channel_health(decoder):
    health = []
    for channel, child in enumerate(decoder.channels):
        result = decoder.channel_results[channel] if channel < len(decoder.channel_results) else None
        reason = result.get('reason', 'no new samples') if result else 'no new samples'
        fresh = len(child.values)
        events=(result.get('quality') or {}).get('events',[]) if result else []
        if result is not None and result.get('scores') is not None:
            status = 'ready'
        elif 'step' in reason or any(e.get('kind')=='step' for e in events):
            status = 'step'
        elif 'amplitude' in reason:
            status = 'amplitude'
        elif 'flat' in reason:
            status = 'flat'
        elif 'collecting' in reason or 'coarse block' in reason:
            status = f'{fresh}/{child.samples}'
        elif 'timeout' in reason:
            status = 'timeout'
        else:
            status = 'invalid' if 'invalid' in reason or 'clock' in reason else 'waiting'
        health.append(dict(channel=channel+1, status=status, reason=reason,
                           fresh_samples=fresh, required_samples=child.samples,
                           quality=result.get('quality') if result else None))
    return health
