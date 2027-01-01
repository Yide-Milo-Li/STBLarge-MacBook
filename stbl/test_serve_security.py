# AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's direction.
"""What a client can hand serve.py's request gate, on a server with no model loaded on a loopback port:
- without --api-key, a request from another site's page (Origin other than the Host: a form's POST would still run) or under
  another host name on a loopback --host (Host: DNS rebinding) is a 403; clients that send no Origin are not affected;
- with --api-key, a request without it is a 401 before its body is read;
- JSON nested past Python's recursion limit is a 400 (not a dead handler thread);
- a body above --max-body-mib is a 413 before it is read; a stalled or idle connection is closed after --socket-timeout-s;
- a Content-Length that is not a number is a 400; on a loopback --host an IP address as the Host passes (a forwarder's
  address), and --allow-host takes a name (any port) or NAME:PORT, while other names and a DNS rebinding stay a 403.

No GPU, no weights, no download.
usage: test_serve_security.py
"""
import http.client
import json
import os
import socket
import sys
import threading
import time
from http.server import ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import serve  # noqa: E402  (importing serve loads no library)

bad = 0


def say(name, ok, detail=""):
    global bad
    bad += not ok
    print(f"{'ok  ' if ok else 'DIFF'} {name}" + (f": {detail}" if detail else ""))


# ---- serve.py's Handler: no model loaded (eng None: a request that passes the gate is a 503, "Loading model")
def ask(port, method, path, body=b"", headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        c.request(method, path, body=body, headers=headers or {})
        r = c.getresponse()
        return r.status, r.read()
    except (ConnectionError, OSError) as e:
        return type(e).__name__, b""
    finally:
        c.close()


class H(serve.Handler):
    eng, api_key, loopback = None, None, True


httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
httpd.daemon_threads = True
port = httpd.server_address[1]
threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True).start()  # (shutdown() waits for one poll)
J = {"Content-Type": "application/json"}
body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
say("serve: a plain request passes the gate", ask(port, "POST", "/v1/chat/completions", body, J)[0] == 503)
say("serve: a request whose Origin is the Host passes", ask(port, "POST", "/v1/chat/completions", body,
                                                           {**J, "Origin": f"http://127.0.0.1:{port}"})[0] == 503)
say("serve: another site's page (Origin) is a 403, POST and GET", ask(port, "POST", "/v1/chat/completions", body,
                                                                     {"Content-Type": "text/plain", "Origin": "https://example.com"})[0] == 403
    and ask(port, "GET", "/v1/models", headers={"Origin": "null"})[0] == 403)
say("serve: a Host that is not a loopback name is a 403 on a loopback --host (DNS rebinding)",
    ask(port, "GET", "/v1/models", headers={"Host": f"rebind.example:{port}"})[0] == 403
    and ask(port, "GET", "/v1/models", headers={"Host": f"localhost:{port}"})[0] == 503
    and ask(port, "GET", "/v1/models", headers={"Host": f"[::1]:{port}"})[0] == 503
    and ask(port, "GET", "/v1/models", headers={"Host": "[bad"})[0] == 403)
H.loopback = False
say("serve: any Host on another --host", ask(port, "GET", "/v1/models", headers={"Host": f"server.example:{port}"})[0] == 503)
say("serve: JSON nested past the recursion limit is a 400", ask(port, "POST", "/v1/chat/completions", b"[" * 100_000, J)[0] == 400)
H.api_key = "k"
say("serve: with --api-key, no key is a 401 (Origin not looked at), the key passes",
    ask(port, "POST", "/v1/chat/completions", body, J)[0] == 401
    and ask(port, "POST", "/v1/chat/completions", body, {**J, "Authorization": "Bearer k", "Origin": "https://example.com"})[0] == 503)
c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
c.putrequest("POST", "/v1/chat/completions")
c.putheader("Content-Length", str(10 ** 12))
c.endheaders()
c.send(b"{" * 4096)
try:
    st = c.getresponse().status
except (ConnectionError, OSError) as e:
    st = type(e).__name__
c.close()
say("serve: a client without the key that announces a terabyte body gets its 401 at once", st == 401, f"{st}")


def big_body(n, auth):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.putrequest("POST", "/v1/chat/completions")
    c.putheader("Content-Length", str(n))
    c.putheader("Authorization", auth)
    c.endheaders()
    c.send(b"{" * 4096)
    try:
        return c.getresponse().status
    except (ConnectionError, OSError) as e:
        return type(e).__name__
    finally:
        c.close()


H.max_body = 1 << 20
say("serve: a body above --max-body-mib is a 413 at once, with the key", big_body((1 << 20) + 1, "Bearer k") == 413
    and ask(port, "POST", "/v1/chat/completions", body, {**J, "Authorization": "Bearer k"})[0] == 503)
H.timeout = 1  # --socket-timeout-s
s_ = socket.create_connection(("127.0.0.1", port))
s_.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer k\r\nContent-Length: 100\r\n\r\n{")
s_.settimeout(10)
t0 = time.time()
try:
    gone = s_.recv(1) == b""
except OSError:
    gone = True
dt = time.time() - t0
s_.close()
say("serve: a client that stops sending its body is let go after --socket-timeout-s", gone and dt < 5, f"closed after {dt:.1f} s")
s_ = socket.create_connection(("127.0.0.1", port))
t0 = time.time()
s_.settimeout(10)
try:
    gone = s_.recv(1) == b""
except OSError:
    gone = True
dt = time.time() - t0
s_.close()
say("serve: an idle connection is closed after --socket-timeout-s", gone and dt < 5, f"closed after {dt:.1f} s")
H.api_key, H.loopback, H.timeout, H.max_body = None, True, 30, 256 << 20
c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
c.putrequest("POST", "/v1/chat/completions")
c.putheader("Content-Length", "abc")
c.endheaders()
try:
    st = c.getresponse().status
except (ConnectionError, OSError, http.client.HTTPException) as e:
    st = type(e).__name__
c.close()
say("serve: a Content-Length that is not a number is a 400", st == 400, f"{st}")
st, rb = ask(port, "GET", "/v1/models", headers={"Host": f"proxy.example:{port}"})
say("serve: a refused Host's reply names --allow-host and --api-key", st == 403 and b"--allow-host" in rb and b"--api-key" in rb, f"{st}")
say("serve: an IP address as the Host passes (a forwarder's address and port)", ask(port, "GET", "/v1/models", headers={"Host": "172.17.0.1:43210"})[0] == 503
    and ask(port, "GET", "/v1/models", headers={"Host": "[fd00::5]:43210"})[0] == 503)
rebind = {**J, "Host": f"attacker.example:{port}", "Origin": f"http://attacker.example:{port}"}  # a rebound name: the page is same-origin
say("serve: DNS rebinding (same-origin page under another name) is a 403", ask(port, "POST", "/v1/chat/completions", body, rebind)[0] == 403)
H.allow_hosts = frozenset({"proxy.example", "pinned.example:9000"})  # --allow-host proxy.example --allow-host pinned.example:9000
say("serve: --allow-host NAME takes that name on any port",
    ask(port, "GET", "/v1/models", headers={"Host": f"proxy.example:{port}"})[0] == 503 and ask(port, "GET", "/v1/models", headers={"Host": "PROXY.example"})[0] == 503)
say("serve: --allow-host NAME:PORT takes that port only", ask(port, "GET", "/v1/models", headers={"Host": "pinned.example:9000"})[0] == 503
    and ask(port, "GET", "/v1/models", headers={"Host": f"pinned.example:{port}"})[0] == 403)
say("serve: with --allow-host, other names and DNS rebinding are still a 403",
    ask(port, "GET", "/v1/models", headers={"Host": f"other.example:{port}"})[0] == 403 and ask(port, "POST", "/v1/chat/completions", body, rebind)[0] == 403)
H.allow_hosts = frozenset()
httpd.shutdown()

print("errors:", bad)
sys.exit(1 if bad else 0)
