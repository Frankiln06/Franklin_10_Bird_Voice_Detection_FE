"""
Small helper: download a bird recording from xeno-canto.org by species name.
Usage:
    python tools/download_bird_audio.py "Parrot"
This will search xeno-canto for the species and download the first available recording as static/audio/Parrot.mp3

Note: requires requests. This script does not bypass licensing — use recordings with proper attribution.
"""
import os
import sys
import requests
from urllib.parse import quote_plus

STATIC_AUDIO_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'static', 'audio')
os.makedirs(STATIC_AUDIO_DIR, exist_ok=True)

API_SEARCH = 'https://www.xeno-canto.org/api/2/recordings?query={}'


def download_first_recording(species_name: str):
    q = quote_plus(species_name)
    url = API_SEARCH.format(q)
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    data = r.json()
    if 'recordings' not in data or len(data['recordings']) == 0:
        print('No recordings found for', species_name)
        return False

    rec = data['recordings'][0]
    file_url = 'https:' + rec['file'] if rec['file'].startswith('//') else rec['file']
    # Determine extension
    ext = os.path.splitext(file_url)[1].split('?')[0]
    out_name = f"{species_name}{ext}"
    out_path = os.path.join(STATIC_AUDIO_DIR, out_name)
    print('Downloading', file_url, '->', out_path)
    with requests.get(file_url, stream=True, timeout=60) as s:
        s.raise_for_status()
        with open(out_path, 'wb') as f:
            for chunk in s.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
    print('Saved to', out_path)
    return True


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python tools/download_bird_audio.py "Species Name"')
        sys.exit(1)
    species = sys.argv[1]
    success = download_first_recording(species)
    if not success:
        sys.exit(2)
    print('Done')
