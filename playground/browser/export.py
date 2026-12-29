"""Build the self-contained five-dice web playground from the checked-in actor export.

No external dependencies, network, checkpoint deserialization or training.
Run from repository root: python -m playground.browser.export --out site
"""
import argparse
import json
from pathlib import Path

WEB = Path(__file__).resolve().parent

def export(out: Path):
    raw = (WEB / 'assets.json').read_text().strip()
    assets = json.loads(raw)
    assert set(assets) == {'ppo','tuned','evidence','checkpoint_sha256'}
    html = (WEB / 'index.html').read_text()
    insertions = {
        'STYLE': '<style>' + (WEB / 'style.css').read_text() + '</style>',
        'ASSETS': '<script>window.LIAR_ASSETS=' + raw.replace('</','<\\/') + ';</script>',
        'ENGINE': '<script>' + (WEB / 'engine.js').read_text() + '</script>',
        'APP': '<script>' + (WEB / 'app.js').read_text() + '</script>',
    }
    for key, value in insertions.items():
        marker = '<!--' + key + '-->'
        assert html.count(marker) == 1, marker
        html = html.replace(marker, value)
    out.mkdir(parents=True,exist_ok=True)
    (out / 'index.html').write_text(html)
    (out / '.nojekyll').touch()
    return out / 'index.html'

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=Path('site'))
    args = p.parse_args()
    print(export(args.out))
