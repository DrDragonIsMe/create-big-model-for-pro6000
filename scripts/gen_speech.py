#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PYTHON = Path('/home/pc/4T/aigc_apps/qwen3-tts/venv/bin/python')


def main():
    parser = argparse.ArgumentParser(description='Qwen3-TTS VoiceDesign 本地语音合成')
    parser.add_argument('text', help='要合成的中文文本')
    parser.add_argument('--instruct', default='自然亲切的普通话讲解声，语速适中，吐字清楚。',
                        help='音色、年龄、性别和语气的自然语言描述')
    parser.add_argument('--out', default=str(ROOT / 'data/output/speech.wav'))
    parser.add_argument('--model', default=str(ROOT / 'models/tts/qwen3-tts-voice-design'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=20261213)
    parser.add_argument('--language', default='Chinese')
    parser.add_argument('--max-new-tokens', type=int, default=2048)
    args = parser.parse_args()

    python = Path(os.environ.get('QWEN_TTS_PYTHON', DEFAULT_PYTHON))
    if not python.is_file():
        parser.error(f'Qwen3-TTS Python 不存在：{python}，可用 QWEN_TTS_PYTHON 指定')
    if not Path(args.model).is_dir():
        parser.error(f'模型不存在：{args.model}，请先运行 ./scripts/manage.sh download qwen3-tts-voice-design')
    output = Path(args.out).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    config = {
        'model_dir': args.model,
        'device': args.device,
        'jobs': [{
            'text': args.text,
            'instruct': args.instruct,
            'language': args.language,
            'out': str(output),
            'seed': args.seed,
            'max_new_tokens': args.max_new_tokens,
        }],
    }
    result = subprocess.run(
        [str(python), str(ROOT / 'scripts/qwen_voice_design_worker.py')],
        input=json.dumps(config, ensure_ascii=False), text=True,
        stdout=subprocess.PIPE, check=False,
    )
    if result.returncode != 0:
        raise SystemExit(result.returncode)
    response = json.loads(result.stdout)
    item = response['results'][0]
    if not item['ok']:
        raise SystemExit(item['error'])
    print(f"output: {item['out']}")


if __name__ == '__main__':
    main()
