from __future__ import annotations

import pytest

from agentdocs.config import Settings
from agentdocs.service import Engine
from helpers import ConceptEmbedder, make_settings


@pytest.fixture
def settings(tmp_path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def engine(settings):
    eng = Engine(settings, embedder=ConceptEmbedder())
    yield eng
    eng.close()


@pytest.fixture
def drive(engine):
    return engine.drive()


@pytest.fixture
def corpus(drive):
    """A small drive with a bit of everything."""
    drive.write(
        "/handbook/payments.md",
        "# Payments\n\n## Refund policy\nCustomers can get their money back within 30 days.\n"
        "Contact support with the order id ORD-1042.\n\n## Invoices\nBilling runs on the 1st.\n",
    )
    drive.write(
        "/handbook/reliability.md",
        "# Reliability\n\nEvery outbound call uses exponential backoff.\n"
        "TODO(alice): fix flaky test in retry_client.py\nMax attempts: 5\n",
    )
    drive.write("/handbook/security/login.md", "# Sign in\n\nSSO is required. Passwords rotate.\n")
    drive.write(
        "/src/retry_client.py",
        "import time\n\n\nclass RetryError(Exception):\n    pass\n\n\n"
        "def call_with_retry(fn, attempts=5):\n    for i in range(attempts):\n"
        "        try:\n            return fn()\n        except IOError:\n"
        "            time.sleep(2 ** i)\n    raise RetryError('gave up')\n",
    )
    drive.write("/notes/pets.txt", "My cat sleeps all day. The kitten plays.\n")
    drive.put("/assets/logo.png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00")
    return drive
