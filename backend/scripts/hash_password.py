"""Print a bcrypt hash for each password given, for the demo users in security/auth.py.

Usage: uv run python scripts/hash_password.py <password> [<password> ...]
"""

import sys

import bcrypt


def main(passwords: list[str]) -> None:
    if not passwords:
        sys.exit(__doc__)
    for password in passwords:
        print(bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=12)).decode())


if __name__ == "__main__":
    main(sys.argv[1:])
