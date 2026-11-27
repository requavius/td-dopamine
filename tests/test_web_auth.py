"""Who counts as a researcher on the website: only someone Cloudflare Access signed in.

Tokens here are signed with a key made for the test, standing in for the Access team's.
"""
import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from temporal.app import web

TEAM, AUD, WHO = "team.cloudflareaccess.com", "aud-tag", "rey@example.com"
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER = rsa.generate_private_key(public_exponent=65537, key_size=2048)


class Keys:  # stands in for PyJWKClient: always hands back the team's public key
    def get_signing_key_from_jwt(self, token):
        return jwt.PyJWK.from_dict(jwt.algorithms.RSAAlgorithm.to_jwk(KEY.public_key(), as_dict=True))


class Client:
    def __init__(self, host):
        self.host = host


class Req:
    def __init__(self, token=None, cookie=None, host="203.0.113.9", headers=None):
        self.headers = {**({"cf-access-jwt-assertion": token} if token else {}), **(headers or {})}
        self.cookies = {"CF_Authorization": cookie} if cookie else {}
        self.client = Client(host)


def token(key=KEY, **over):
    claims = {"email": WHO, "aud": [AUD], "iss": f"https://{TEAM}", "exp": time.time() + 600, **over}
    return jwt.encode(claims, key, algorithm="RS256")


@pytest.fixture(autouse=True)
def access(monkeypatch):
    monkeypatch.setattr(web, "ACCESS_TEAM", TEAM)
    monkeypatch.setattr(web, "ACCESS_AUD", AUD)
    monkeypatch.setattr(web, "RESEARCHERS", {WHO})
    monkeypatch.setattr(web, "LOCAL_ADMIN", "")
    monkeypatch.setattr(web, "_jwks", Keys())


def test_a_signed_in_researcher_counts():
    assert web.researcher_of(Req(token())) == WHO
    assert web.researcher_of(Req(cookie=token())) == WHO


@pytest.mark.parametrize("bad", [
    token(OTHER),                                 # not signed by the team
    token(aud=["someone-else"]),                  # another application's token
    token(iss="https://evil.cloudflareaccess.com"),
    token(exp=time.time() - 60),                  # expired
    token(email="stranger@example.com"),          # signed in, but not a researcher
    "not.a.token",
])
def test_anything_else_does_not(bad):
    assert web.researcher_of(Req(bad)) is None


def test_no_token_no_researcher():
    assert web.researcher_of(Req()) is None


def test_local_admin_only_from_this_machine(monkeypatch):
    monkeypatch.setattr(web, "LOCAL_ADMIN", WHO)
    assert web.researcher_of(Req(host="127.0.0.1")) == WHO
    assert web.researcher_of(Req(host="203.0.113.9")) is None
    # Through a tunnel the request also arrives from this machine, but Cloudflare marks it.
    assert web.researcher_of(Req(host="127.0.0.1", headers={"cf-connecting-ip": "203.0.113.9"})) is None


def test_the_panel_opens_fit_and_configuration_to_guests_but_not_data(monkeypatch):
    monkeypatch.setattr(web, "PANEL", True)
    guest = web.me(Req())
    assert guest["panel"] and not guest["admin"]
    data = web.open_session(web.Open(), Req())
    _, app = web._sessions[data["token"]]
    assert data["panel"] and not data["saved"]
    web.settings(web.Settings(token=data["token"], settings={"target": 0.6}))
    app.on_close()
    with pytest.raises(web.HTTPException):
        web.data(Req())
    monkeypatch.setattr(web, "PANEL", False)
    assert not web.me(Req())["panel"]


def test_the_page_tags_its_scripts_so_no_cache_serves_old_ones():
    html = web.index().body.decode()
    assert '/static/dash/app.js?v=' in html and '/static/dash/app.css?v=' in html
    assert '"/static/dash/app.js"' not in html
