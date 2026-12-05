"""Native RIFE/FILM interpolation across streaming chunk and scene boundaries."""
import torch

def chunks(source, model, factor, cut_frames=(), loop=False):
    if factor == 1:
        yield from source
        return
    if model is None:
        raise ValueError('Frame interpolation needs the native Frame Interpolation Model Loader connected to Render')
    from comfy_extras.nodes_frame_interpolation import FrameInterpolate
    previous, first, emitted = None, None, 0
    cuts = sorted(set(cut_frames))
    def segments():
        for position, images in source:
            edges = [0] + [cut - position for cut in cuts if position < cut < position + len(images)] + [len(images)]
            for a, b in zip(edges, edges[1:]):
                if b > a:
                    yield position + a, images[a:b]
    for position, images in segments():
        if not len(images): continue
        if loop and first is None:
            first = images[:1].clone()
        if previous is not None and position in cuts:
            # An explicit edit is a cut, not missing motion to synthesize.
            final = previous.repeat(factor, 1, 1, 1)
            yield emitted, final
            emitted += len(final)
            previous = None
        for start in range(0, len(images), 8):
            batch = images[start:start + 8]
            combined = torch.cat((previous, batch), 0) if previous is not None else batch
            if len(combined) < 2:
                previous = combined[-1:].clone(); continue
            output = FrameInterpolate.execute(model, combined, factor)
            values = output.result if hasattr(output, 'result') else output.args
            interpolated = values[0].detach().cpu()
            wanted = (len(combined) - 1) * factor + 1
            if len(interpolated) != wanted or tuple(interpolated.shape[1:]) != tuple(combined.shape[1:]):
                raise ValueError('Interpolation model changed frame count or geometry unexpectedly')
            part = interpolated[:-1]
            yield emitted, part
            emitted += len(part); previous = batch[-1:].clone()
    if previous is not None:
        if loop:
            output = FrameInterpolate.execute(model, torch.cat((previous, first), 0), factor)
            values = output.result if hasattr(output, 'result') else output.args
            final = values[0].detach().cpu()
            if len(final) != factor + 1 or tuple(final.shape[1:]) != tuple(previous.shape[1:]):
                raise ValueError('Interpolation changed the loop boundary geometry or frame count')
            final = final[:-1]
        else:
            final = previous.repeat(factor, 1, 1, 1)
        yield emitted, final
