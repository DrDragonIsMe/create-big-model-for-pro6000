#!/usr/bin/env python3
import json
import os
import sys


class StdoutToStderr:
    def __init__(self):
        self.real_stdout = sys.stdout

    def __enter__(self):
        sys.stdout = sys.stderr
        return self

    def __exit__(self, *args):
        sys.stdout = self.real_stdout
        return False


def main():
    config = json.load(sys.stdin)
    device = str(config.get('device', 'cuda:0'))
    if device.startswith('cuda:'):
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', device.split(':', 1)[1])

    with StdoutToStderr():
        import soundfile as sf
        import torch
        from qwen_tts import Qwen3TTSModel

        dtype = {
            'bfloat16': torch.bfloat16,
            'float16': torch.float16,
            'float32': torch.float32,
        }[config.get('dtype', 'bfloat16')]
        model = Qwen3TTSModel.from_pretrained(
            config['model_dir'],
            device_map='cuda:0' if device != 'cpu' else 'cpu',
            dtype=dtype,
            attn_implementation=config.get('attn_implementation', 'sdpa'),
        )
        results = []
        for item in config['jobs']:
            try:
                seed = int(item.get('seed', 20261213))
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                wavs, sample_rate = model.generate_voice_design(
                    text=item['text'],
                    language=item.get('language', 'Chinese'),
                    instruct=item['instruct'],
                    max_new_tokens=int(item.get('max_new_tokens', 2048)),
                    do_sample=True,
                    top_k=int(item.get('top_k', 50)),
                    top_p=float(item.get('top_p', 0.9)),
                    temperature=float(item.get('temperature', 0.7)),
                    repetition_penalty=float(item.get('repetition_penalty', 1.05)),
                )
                sf.write(item['out'], wavs[0], sample_rate)
                results.append({'out': item['out'], 'ok': True, 'error': None})
            except Exception as exc:
                results.append({'out': item.get('out'), 'ok': False, 'error': str(exc)})
    json.dump({'results': results}, sys.stdout, ensure_ascii=False)


if __name__ == '__main__':
    main()
