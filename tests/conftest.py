# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared test setup."""

import pytest


@pytest.fixture(autouse=True)
def _no_fintyche_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests see FinTyche's defaults, whatever the shell running them sets."""
    for name in ("FINTYCHE_MAX_AUTO_FIXES", "FINTYCHE_MAX_TOKENS"):
        monkeypatch.delenv(name, raising=False)
