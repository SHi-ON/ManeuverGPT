"""Local stand-in for the paid LLM: OpenAI chat API with SCRIPTED answers.

It is no language model. The enricher gets a fixed text, the driver a fixed
maneuver file, and the validator repeats the JSON it finds in its own prompt, so
the test shows whether the agents really hand the maneuver on.
"""

import argparse
import http.server
import json
import pathlib
import time


def last_json(text):
    """Return the last complete JSON object with phase_1 to phase_5, or None."""
    decoder = json.JSONDecoder()
    found = None
    pos = text.find('{')
    while pos >= 0:
        try:
            obj, end = decoder.raw_decode(text, pos)
        except ValueError:
            pos = text.find('{', pos + 1)
            continue
        if isinstance(obj, dict) and all(f'phase_{i}' in obj for i in range(1, 6)):
            found = obj
        pos = text.find('{', end)
    return found


class Handler(http.server.BaseHTTPRequestHandler):
    maneuver = ''
    record = None

    def log_message(self, *args):
        """Keep the console quiet."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        prompt = '\n'.join(str(m.get('content')) for m in body.get('messages', []))
        if 'Query Enrichment Specialist' in prompt:
            role, answer = 'enricher', 'maneuver: J-turn\nphases: 5\nenvironment: open lot'
        elif 'Maneuver Generation Engineer' in prompt:
            role, answer = 'driver', self.maneuver
        elif 'Maneuver Quality Assurance' in prompt:
            role = 'validator'
            seen = last_json(prompt)
            answer = json.dumps(seen) if seen else 'NO MANEUVER IN THE PROMPT'
        else:
            role, answer = 'unknown', 'no script for this prompt'
        with open(self.record, 'a') as handle:
            handle.write(json.dumps({'role': role, 'model': body.get('model'), 'messages': body.get('messages'), 'answer': answer}) + '\n')
        text = f'Thought: I now can give a great answer\nFinal Answer: {answer}'
        reply = {
            'id': 'scripted',
            'object': 'chat.completion',
            'created': int(time.time()),
            'model': body.get('model', 'scripted'),
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': text}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
        }
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8011)
    parser.add_argument('--maneuver', type=pathlib.Path, required=True)
    parser.add_argument('--record', type=pathlib.Path, required=True)
    args = parser.parse_args()
    Handler.maneuver = args.maneuver.read_text()
    Handler.record = args.record
    http.server.ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
