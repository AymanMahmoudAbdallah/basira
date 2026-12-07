import glob, json, os, re, subprocess, time, urllib.request

REP = '/content/basira/frontend/report_sup.txt'
LIVE = '/content/live_url.txt'
QUICKF = '/content/quick_url.txt'
NGROK_API = 'http://127.0.0.1:4040/api/tunnels'
NGDOM = '/content/ngrok_domain.txt'

def ngrok_domain():
    try:
        d = open(NGDOM).read().strip()
        return d or None
    except Exception:
        return None

def start_ngrok():
    d = ngrok_domain()
    if not d:
        return False
    try:
        subprocess.run(['pkill', '-f', 'ngrok http'], capture_output=True)
    except Exception:
        pass
    time.sleep(1)
    try:
        subprocess.Popen(['ngrok', 'http', '8000', '--url=' + d, '--log=/tmp/ngrok.log', '--log-format=logfmt'], stdout=open('/tmp/ngrok_start.log', 'ab'), stderr=subprocess.STDOUT, start_new_session=True)
        log('STARTED ngrok on ' + d)
        return True
    except Exception as e:
        log('NGROKSTART_ERR %r' % (e,))
        return False

def log(m):
    line = '%s %s' % (time.strftime('%H:%M:%S'), m)
    print(line, flush=True)
    try:
        with open(REP, 'a') as f:
            f.write(line + '\n')
    except Exception:
        pass

def healthy(url, timeout=10):
    try:
        req = urllib.request.Request(url.rstrip('/') + '/health', headers={'ngrok-skip-browser-warning': 'true'})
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

def quick_url():
    try:
        if os.path.exists(QUICKF):
            u = open(QUICKF).read().strip()
            if u:
                return u
    except Exception:
        pass
    for p in glob.glob('/content/*.log') + glob.glob('/tmp/*.log'):
        try:
            m = re.findall(r'https://[a-z0-9-]+\.trycloudflare\.com', open(p, errors='ignore').read())
        except Exception:
            continue
        if m:
            return m[-1]
    return None

def uvicorn_cmd():
    best = None
    for p in glob.glob('/proc/[0-9]*/cmdline'):
        try:
            parts = [x.decode('utf8', 'ignore') for x in open(p, 'rb').read().split(b'\x00') if x]
        except Exception:
            continue
        if not parts:
            continue
        j = ' '.join(parts)
        if 'supervisor' in j or 'grep' in j:
            continue
        if ('uvicorn' in j) or (':app' in j and 'python' in j):
            if 'main:app' in j:
                return parts
            if best is None:
                best = parts
    return best

def start_uvicorn(cmd):
    env = dict(os.environ)
    env.setdefault('BASIRA_MAX_UPLOAD_MB', '200')
    subprocess.Popen(cmd, cwd='/content/basira', env=env, stdout=open('/tmp/uvicorn_sup.log', 'ab'), stderr=subprocess.STDOUT, start_new_session=True)
    log('RESTARTED uvicorn: ' + ' '.join(cmd))

def main():
    last = None
    fails = 0
    cmd = uvicorn_cmd()
    log('SUPERVISOR start; uvicorn cmd found: %s' % (bool(cmd)))
    while True:
        try:
            if healthy('http://127.0.0.1:8000'):
                fails = 0
            else:
                fails += 1
                if fails >= 2 and cmd:
                    log('local /health down twice; restarting uvicorn')
                    start_uvicorn(cmd)
                    fails = 0
                    time.sleep(10)
            live = None
            nu = ngrok_url()
            if not nu:
                if start_ngrok():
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
