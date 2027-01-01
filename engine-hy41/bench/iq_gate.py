#!/usr/bin/env python3
"""One load per test. Only `prepare` is CPU-only. Run the other stages under a GPU lease."""
import argparse
import http.client
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT.parent / 'build' / 'hy41-gguf'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('stage', choices=['prepare', 'http', 'counts', 'control', 'hot', 'lookup', 'draft',
                                      'overlap', 'guess', 'warps', 'chunks', 'wide'])
parser.add_argument('directory', type=Path, help='directory of main GGUF, DFly and hf/')
parser.add_argument('engram', type=Path)
parser.add_argument('template', type=Path)
parser.add_argument('work', type=Path, help='private test directory, shared between stages')
parser.add_argument('--tokens', type=Path, help='override held-out count-prefixed benchmark IDs')
parser.add_argument('--slots', type=int)
parser.add_argument('--hot', action='store_true', help='use measured counts in a server or sweep')
args = parser.parse_args()
main = args.directory / 'Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf'
draft = args.directory / 'dfly-Hy4.1-flash-Q8_0.gguf'
hf = args.directory / 'hf'
counts = args.work / 'counts.txt'
stage = args.stage
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ.setdefault('HY41_P2P', '0')


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def prepare():
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(hf / 'tokenizer.json'))
    args.work.mkdir(parents=True, mode=0o700, exist_ok=True)
    # Keep the calibration and comparison text disjoint. Replace these small
    # synthetic samples with representative, non-sensitive material for tuning.
    code = (ROOT / 'src/hy41_iq_plan.hpp').read_text()
    for name, n in [('mixed', 8192), ('held', 4096)]:
        ids = [120000]
        for i in range(n):
            if name == 'mixed':
                call = ('<tool_calls:opensource><tool_call:opensource>weather<arg_key:opensource>city</arg_key:opensource>'
                        f'<arg_value:opensource>Oslo {i}</arg_value:opensource></tool_call:opensource></tool_calls:opensource>')
                text = (f'At {i}:42 the river rose. We checked the gauge and called the ferry operator. '
                        f'How many boats can cross before the tide turns?\n记录第{i}次过河水位，标明时间、风向和等待人数。请按时间排序。\n'
                        + code[180*i % len(code):180*i % len(code)+180] + '\n' + call + '\n')
            else:
                text = (f'Chapter {i}. Mara stopped beside the old railway station and drew a map of the mountain pass. '
                        f'The path bends west for {i+3} miles. Explain how to reconstruct the route.\n'
                        f'第{i}站：怎样计算每段路程？\ndef segment_{i}(a, b):\n    return sum(abs(x-y) for x, y in zip(a, b))\n')
            ids += tokenizer.encode(text, add_special_tokens=False).ids
            if len(ids) >= n:
                break
        require(len(ids) >= n and min(ids) >= 0 and max(ids) < 120832, 'invalid calibration IDs')
        (args.work / (name + '.bin')).write_bytes(struct.pack(f'<{n+1}i', n, *ids[:n]))
        print(name, n)


def bench():
    if stage == 'warps':
        for card in (0, 1):
            for warps in (4, 2, 8, 4):
                print('card', card, 'warps', warps, flush=True)
                subprocess.run([BIN / 'mb_iq', main, args.engram, str(card), '0', '1', '16', '80', str(warps)], check=True)
        return
    tokens = args.tokens or args.work / ('mixed.bin' if stage == 'counts' else 'held.bin')
    cmd = [BIN / 'hy41-iq', '--model', main, '--engram', args.engram, '--tokens', tokens]
    if args.hot or stage == 'hot':
        cmd += ['--hot', counts]
    if stage == 'counts':
        cmd += ['--counts', counts]
    elif stage == 'chunks':
        cmd += ['--chunk', '4096', '--n', '4096', '--sweep', '2', '--reps', '2']
    elif stage == 'guess':
        os.environ['HY41_IQ_GUESS'] = '1'
        cmd += ['--sweep', '3', '--n', '2048', '--gen', '128']
    elif stage == 'overlap':
        os.environ['HY41_IQ_PROFILE'] = '1'
        cmd += ['--sweep', '1', '--n', '2048', '--gen', '96']
    else:
        cmd += ['--n', '2048', '--gen', '256', '--reps', '2']
    slots = args.slots or (80 if stage == 'chunks' else 88)
    subprocess.run(cmd + ['--slots', str(slots)], check=True)


def http_gate():
    # Reserve a local ephemeral port before the server is started.
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    ctx = '64k' if stage == 'wide' else '32k'
    os.environ['PYTHON'] = sys.executable
    os.environ['HY41_LOOKUP'] = '7' if stage in ('lookup', 'draft') else '0'
    os.environ['HY41_SPEC'] = '7' if stage == 'draft' else '0'
    os.environ['HY41_CHECK_SNAPS'] = '1' if stage == 'http' else '0'
    if args.hot:
        os.environ['HY41_IQ_HOT'] = str(counts)
    if args.slots:
        os.environ['HY41_SLOTS'] = str(args.slots)
    cmd = [ROOT / 'serve/hy41-iq', '--model', hf, '--gguf', main, '--engram', args.engram,
           '--chat-template', args.template, '--port', str(port), '-c', ctx]
    if stage == 'draft':
        cmd += ['--draft', draft]
    chat = '/v1/chat/completions'

    def request(path, data=None, status=200):
        con = http.client.HTTPConnection('127.0.0.1', port, timeout=240)
        try:
            con.request('GET' if data is None else 'POST', path, None if data is None else json.dumps(data),
                        {'Content-Type': 'application/json'})
            r = con.getresponse()
            require(r.status == status, f'{path}: expected {status}, got {r.status}')
            if data and data.get('stream') and status == 200:
                chunks = []
                for line in r:
                    if not line.startswith(b'data:'):
                        continue
                    if line[5:].strip() == b'[DONE]':
                        require(chunks, 'empty SSE stream')
                        return chunks
                    chunks.append(json.loads(line[5:]))
                raise RuntimeError('SSE stream lacks [DONE]')
            return json.loads(r.read())
        finally:
            con.close()

    def ask(messages, n=32, stream=False, **options):
        data = dict(messages=messages, temperature=0, stream=stream, max_tokens=n, reasoning_effort='none')
        data.update(options)
        reply = request(chat, data)
        last = reply[-1] if stream else reply
        t, u = last['timings'], last['usage']
        require(t['cache_n'] + t['prompt_n'] == u['prompt_tokens'] and t['predicted_n'] == u['completion_tokens']
                and t['prompt_ms'] >= 0 and t['predicted_ms'] >= 0 and u['total_tokens'] == u['prompt_tokens'] + u['completion_tokens'],
                'inconsistent timings or usage')
        print('stream' if stream else 'plain', t, flush=True)
        if stream:
            return t, ''.join(x['choices'][0]['delta'].get('content') or '' for x in reply)
        return t, last['choices'][0]['message']

    def cancelled(streaming):
        # Break a real request after it has reached the only active slot.
        con = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        con.request('POST', chat, json.dumps(dict(messages=[user('List all integers from 1 to 5000 in order.')],
                                                 stream=streaming, max_tokens=4096, temperature=0)))
        deadline = time.monotonic() + 8
        while not request('/slots')[0]['is_processing']:
            require(time.monotonic() < deadline, 'request did not enter slot')
            time.sleep(.05)
        con.close()
        start = time.monotonic()
        while request('/slots')[0]['is_processing']:
            require(time.monotonic() - start < 5, 'disconnect did not stop generation')
            time.sleep(.1)
        print('disconnect', streaming, round(time.monotonic() - start, 3), 's')

    def user(text):
        return {'role': 'user', 'content': text}

    start = time.monotonic()
    proc = subprocess.Popen(cmd)
    try:
        # Health must say loading before it says ready. Never log prompts or replies.
        while True:
            try:
                require(request('/health', status=503)['status'] == 'loading', 'early ready')
                break
            except ConnectionRefusedError:
                require(proc.poll() is None and time.monotonic() - start < 20, 'server did not bind')
                time.sleep(.1)
        request(chat, {'messages': [user('Are you ready?')]}, 503)
        while True:
            require(proc.poll() is None and time.monotonic() - start < 360, 'load failed or timed out')
            con = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
            try:
                con.request('GET', '/health')
                r = con.getresponse()
                health = json.loads(r.read())
                if r.status == 200:
                    require(health['status'] == 'ok', 'health status')
                    break
                require(r.status == 503, 'health failed')
            finally:
                con.close()
            time.sleep(1)
        print('ready_s', round(time.monotonic() - start, 2), flush=True)
        require(request('/v1/models')['data'][0]['meta']['n_ctx'] == int(ctx[:-1])*1024, 'context mismatch')
        require(not request('/props')['modalities']['vision'], 'unexpected vision support')
        request(chat, {'messages': [user([{'type': 'image_url', 'image_url': {'url': 'not-an-image'}}])]}, 400)
        request(chat, {'messages': [user(' word' * 70000)]}, 400)
        if stage == 'wide':
            t, _ = ask([user(' sky' * 33000 + ' Name a color.')], 8)
            require(t['prompt_n'] > 32768, 'did not cross 32k')
            return
        # Same material and parameters in the no-draft, lookup and DFly runs.
        for i, text in enumerate(['Continue this sequence up to 1000: ' + ', '.join(str(j) for j in range(60)),
                                  'Write a Python function for a stable topological sort and explain the complexity.',
                                  '用中文解释为什么河流会形成弯道，给出两个例子。']):
            t, ans = ask([user(text)], 128)
            require(ans.get('content'), 'empty answer')
            ref = args.work / f'greedy-{i}.txt'
            if stage == 'http':
                ref.write_text(ans['content'])
            else:
                print('matches_plain', i, ref.read_text() == ans['content'])
        if stage != 'http':
            return
        long = ' coastline' * 2700 + ' first' + ' forest' * 2200 + ' Say hello.'
        a, msg = ask([user(long)], 12)
        require(a['prompt_n'] > 4096, 'ring test too short')
        follow = [user(long), {'role': 'assistant', 'content': msg['content']}, user('Again?')]
        b, text = ask(follow, 12, True, chat_template_kwargs={'enable_thinking': False})
        require(text and b['cache_n'] > 4096, 'follow-up reread the prompt')
        c, _ = ask([user(long.replace(' first', ' second'))], 12)
        require(2048 <= c['cache_n'] < 3000, 'edited prefix did not restore a snapshot')
        _, thinking = ask([user('What is 17 times 23?')], 32, reasoning_effort='high')
        require(thinking.get('reasoning_content'), 'no separate thought text')
        tools = [{'type': 'function', 'function': {'name': 'weather', 'description': 'Get current weather',
                  'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]
        _, tool = ask([user('Call weather for Oslo now. Use the provided function.')], 128, tools=tools)
        fn = tool['tool_calls'][0]['function']
        require(fn['name'] == 'weather' and 'Oslo' in json.loads(fn['arguments'])['city'], 'bad tool call')
        for stream in (False, True):
            cancelled(stream)
            ask([user('Say OK.')], 4)
    finally:
        if proc.poll() is None:
            start = time.monotonic()
            proc.terminate()
            rc = proc.wait(timeout=30)
            elapsed = time.monotonic() - start
            print('shutdown_s', round(elapsed, 2), 'exit', rc)
            require(rc == 0 and elapsed <= 5, 'check worker and pinned RAM release')


if __name__ == '__main__':
    if stage == 'prepare':
        prepare()
    elif stage in ('http', 'lookup', 'draft', 'wide'):
        http_gate()
    else:
        bench()
