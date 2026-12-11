"""Local secret filter. Runs before anything is stored or sent to a cloud model."""
import re

# A secret's name may be a part of a longer one: GATEWAY_TOKEN, db-password, "accessToken".
# In capitals any *_KEY counts: C2L_LLM_KEY, RESTIC_KEY.
_NAME = (r"(?:(?:(?<![A-Za-z])|(?-i:(?<=[a-z])(?=[A-Z])))"
         r"(?:pass(?!age|ed|es|ing|ive)(?:word|wd|phrase)?|secret|token(?!s\b)|api[_-]?key|access[_-]?key|private[_-]?key|парол[ья])\w{0,40}(?<!_env)(?<!_env_var)"
         r"|(?-i:(?<![A-Za-z0-9_])[A-Z][A-Z0-9_]{0,60}_KEY\b))")
# Not a value: $VAR, <placeholder>, {expr}; a path to the file with the secret is not one either.
_VALUE = r"(?![$<{\[(]|~/|\.{1,2}/|/(?:home|Users|root|etc|run|var|opt|mnt|srv|usr)/)"
_RULES = [
    ("private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S)),
    ("jwt", re.compile(r"\beyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]{8,}\b")),
    ("token", re.compile(r"\b(?:sk-[\w-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|AKIA[0-9A-Z]{16}|AIza[\w-]{30,}|xox[abprs]-[\w-]{10,})\b")),
    # A VPN or proxy share link is itself the key, also without a password part: vless://<uuid>@host, vmess://<base64>.
    ("proxy-link", re.compile(r"(?i)\b(?:vless|vmess|trojan|ssr?|hysteria2?|hy2|tuic|wireguard)://(?![$<{\[(])[^\s'\"`<>)\]]{8,}")),
    ("url-credentials", re.compile(r"(?<=://)[^\s/:@]+:[^\s/@]+(?=@)")),
    ("bearer", re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]{16,}")),
    ("basic", re.compile(r"(?i)\b(authorization:\s*basic)\s+[A-Za-z0-9+/=]{8,}")),
    ("flag", re.compile(r"(?i)((?<![\w-])--[\w-]*(?:password|passwd|token|secret|api-key)\s+|\s(?:-u|--user)\s+['\"]?[^\s:'\"$]+:)"
                        r"(?:(['\"])(?!-)" + _VALUE + r"(?:(?!\2)[^\n]){6,300}\2|['\"]?(?!-)" + _VALUE + r"[^\s'\"]{6,})")),
    # The value has a Latin letter or a digit, so "пароль: хранится в сейфе" stays. In quotes it may contain spaces.
    ("assignment", re.compile(r"(?i)(" + _NAME + r"\\?['\"]?\s*[:=]\s*)(?:(\\?['\"])" + _VALUE
                              + r"(?=(?:(?!\2)[^\n]){0,300}?[a-z0-9])(?:(?!\2)(?:\\.|[^\n\\])){6,300}\2"
                              r"|\\?['\"]?" + _VALUE + r"(?=[^\s'\",;]*[a-z0-9])[^\s'\",;\\]{6,})")),
]
# Command output is full of hashes and random ids that no rule above can tell from a key. Nobody searches for them.
_OPAQUE = re.compile(r"\b[0-9a-f]{32,}\b|(?<![\w/+-])(?=[\w+]*[a-z])(?=[\w+]*[A-Z])(?=[\w+]*\d)[\w+]{32,}={0,2}")


def redact(text: str) -> tuple[str, int]:
    """Return (clean text, number of replacements)."""
    n = 0
    for kind, rx in _RULES:
        if rx.groups:
            text, k = rx.subn(lambda m: m.group(1) + (" " if kind in ("bearer", "basic") else "") + f"[REDACTED:{kind}]", text)
        else:
            text, k = rx.subn(f"[REDACTED:{kind}]", text)
        n += k
    return text, n


def mask_opaque(text: str) -> str:
    """Replace hashes and random strings in tool calls and their output."""
    return _OPAQUE.sub("[…]", text)
