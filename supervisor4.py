"""Basira tunnel + API supervisor.

Watches the API on 127.0.0.1:8000 and both public tunnels, keeps the ngrok
static hostname first and the Cloudflare quick tunnel as standby, and writes
whichever is live to <base>/live_url.txt.

The path base is configurable (BASIRA_BASE, default /content) so the same file
runs from /content or from a repo checkout. The API is restarted only when it
is down AND no upload is in flight, because upload sessions live in memory.
"""
import glob, json, os, re, subprocess, time, urllib.request

BASE = os.environ.get('BASIRA_BASE', '/content')
ROOT = os.environ.get('BASIRA_ROOT', os.path.join(BASE, 'basira'))
REP = os.path.join(ROOT, 'frontend', 'report_sup.txt')
LIVE = os.path.join(BASE, 'live_url.txt')
QUICKF = os.path.join(BASE, 'quick_url.txt')
NGDOM = os.path.join(BASE, 'ngrok_domain.txt')
CHUNK_DIR = os.environ.get('BASIRA_CHUNK_DIR', os.path.join(ROOT, 'app', 'storage', 'chunk_uploads'))
NGROK_API = 'http://127.0.0.1:4040/api/tunnels'
DEFAULT_DOMAIN = 'octopus-unglazed-cane.ngrok-free.dev'
UPLOAD_QUIET_SEC = 180


def log(msg):
    line = '%s %s' % (time.strftime('%H:%M:%S'), msg)
    print(line, flush=True)
    try:
        with open(REP, 'a') as f:
            f.write(line + '\n')
    except Exception:
        pass


def healthy(url, timeout=10):
    try:
        req = urllib.request.Request(url.rstrip('/') + '/health',
                                     headers={'ngrok-skip-browser-warning': 'true'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def ngrok_url():
    try:
        d = json.load(urllib.request.urlopen(NGROK_API, timeout=5))
        for t in d.get('tunnels', []):
            u = str(t.get('public_url', ''))
            if u.startswith('https'):
                return u
    except Exception:
        pass
    return None


def ngrok_domain():
    try:
        d = open(NGDOM).read().strip()
        if d:
            return d
    except Exception:
        pass
    return DEFAULT_DOMAIN


def start_ngrok():
    domain = ngrok_domain()
    try:
        subprocess.run(['pkill', '-f', 'ngrok http'], capture_output=True)
    except Exception:
        pass
    time.sleep(1)
    try:
        subprocess.Popen(['ngrok', 'http', '8000', '--url=' + domain,
                          '--log=' + os.path.join(BASE, 'ngrok.log'), '--log-format=logfmt'],
                         stdout=open(os.path.join(BASE, 'ngrok_start.log'), 'ab'),
                         stderr=subprocess.STDOUT, start_new_session=True)
        log('STARTED ngrok on ' + domain)
        return True
    except Exception as e:
        log('NGROKSTART_ERR %r' % (e,))
        return False


def quick_url():
    try:
        u = open(QUICKF).read().strip()
        if u:
            return u
    except Exception:
        pass
    for p in glob.glob(os.path.join(BASE, '*.log')) + glob.glob('/tmp/*.log'):
        try:
            m = re.findall(r'https://[a-z0-9-]+\.trycloudflare\.com', open(p, errors='ignore').read())
        except Exception:
            continue
        if m:
            return m[-1]
    return None


def upload_in_progress(window=UPLOAD_QUIET_SEC):
    """True when the chunk store has seen a write recently: an upload is arriving."""
    now = time.time()
    try:
        for dirpath, _dirnames, filenames in os.walk(CHUNK_DIR):
            try:
                if now - os.path.getmtime(dirpath) <= window:
                    return True
            except Exception:
                pass
            for name in filenames:
                try:
                    if now - os.path.getmtime(os.path.join(dirpath, name)) <= window:
                        return True
                except Exception:
                    pass
    except Exception:
        pass
    return False


def api_cmd():
    """The API command line: run_app.py first, an older uvicorn app as fallback."""
    fallback = None
    for p in glob.glob('/proc/[0-9]*/cmdline'):
        try:
            parts = [x.decode('utf8', 'ignore') for x in open(p, 'rb').read().split(b'\x00') if x]
        except Exception:
            continue
        if not parts:
            continue
        joined = ' '.join(parts)
        if 'supervisor' in joined or 'grep' in joined:
            continue
        if 'run_app.py' in joined:
            return parts
        if ('uvicorn' in joined) or (':app' in joined and 'python' in joined):
            if fallback is None:
                fallback = parts
    return fallback


def start_api(cmd):
    env = dict(os.environ)
    env.setdefault('BASIRA_MAX_UPLOAD_MB', '200')
    cwd = ROOT if os.path.isdir(ROOT) else os.getcwd()
    try:
        subprocess.Popen(cmd, cwd=cwd, env=env,
                         stdout=open(os.path.join(BASE, 'api_sup.log'), 'ab'),
                         stderr=subprocess.STDOUT, start_new_session=True)
        log('RESTARTED API: ' + ' '.join(cmd))
    except Exception as e:
        log('APISTART_ERR %r' % (e,))


def main():
    last = None
    fails = 0
    cmd = api_cmd()
    log('SUPERVISOR start; base=%s root=%s api cmd found=%s' % (BASE, ROOT, bool(cmd)))
    while True:
        try:
            if healthy('http://127.0.0.1:8000'):
                fails = 0
            else:
                fails += 1
                if fails >= 2:
                    if upload_in_progress():
                        log('API down, but chunks are still arriving: not restarting')
                    elif cmd:
                        start_api(cmd)
                        fails = 0
                        time.sleep(10)
                    else:
                        log('API down and no command line to restart it')
            live = None
            nu = ngrok_url()
            if not nu and start_ngrok():
                time.sleep(10)
                nu = ngrok_url()
            if nu and healthy(nu):
                live = nu
            else:
                qu = quick_url()
                if qu:
                    live = qu
            if live and live != last:
                try:
                    with open(LIVE, 'w') as f:
                        f.write(live + '\n')
                except Exception:
                    pass
                log('LIVE ' + live + (' (ngrok)' if live == nu else ' (quick tunnel)'))
                last = live
        except Exception as e:
            log('LOOPERR %r' % (e,))
        time.sleep(45)


main()
