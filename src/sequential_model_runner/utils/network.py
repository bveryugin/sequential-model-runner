import requests

DEFAULT_HEADERS = {"Content-Type": "application/json"}

def get(url, timeout=5, headers=DEFAULT_HEADERS):
    return requests.get(url, timeout=timeout, headers=headers)


def post(url, json=None, timeout=60, headers=DEFAULT_HEADERS):
    return requests.post(url, json=json, timeout=timeout, headers=headers)