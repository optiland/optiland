.. _documentation_operations:

Documentation Site Operations
=============================

This page is the runbook for the documentation site at
https://docs.optiland.org/. It describes how the site is built, deployed,
validated and rolled back. Writing documentation itself is covered in
:doc:`../contributing`.

Architecture
------------

.. code-block:: text

   optiland/optiland (docs/, notebooks, docstrings)
        │  pull request / push to master
        ▼
   GitHub Actions "Docs" workflow
        │  Sphinx build → validate_build.py → Pages artifact
        ▼
   GitHub Pages (the Pages site of optiland/optiland)
        │  custom domain
        ▼
   https://docs.optiland.org/…

   https://www.optiland.org/docs/…  ── 308 ──▶  https://docs.optiland.org/…
   (redirect in optiland/optiland-website, Next.js)

- **Single source of truth.** Every page comes from ``docs/`` in
  ``optiland/optiland`` (``.rst`` pages, ``.ipynb`` notebooks committed with
  their outputs) or from Python docstrings (API reference via ``autodoc`` /
  ``autosummary``). The website repository holds redirects only; it never
  contains documentation content.
- **Canonical URLs.** ``docs/conf.py`` sets ``html_baseurl`` to
  ``https://docs.optiland.org/``; every page carries a matching
  ``<link rel="canonical">``, the sitemap uses the same base, and every
  build writes a ``robots.txt`` that allows crawling and names the sitemap.
- **Build identity.** Every build writes ``_meta/build.json`` (source commit,
  version, build time). The footer of every page links to it.
- **Version.** ``release`` is derived from the installed package metadata
  (``versioningit``), so a build from ``master`` is labelled with the honest
  development version (for example ``0.6.3.post49+g<sha>``). It is never
  hardcoded.
- **Code highlighting.** Colours come from the ``a11y-high-contrast``
  Pygments styles selected in ``docs/conf.py`` plus a few overrides in
  ``docs/_static/optiland-docs.css``. Pygments only marks ``def``/``class``
  names, so the local extension ``docs/_ext/optiland_pygments.py`` extends the
  ``python``, ``pycon`` and ``ipython3`` lexers to tag function and method
  calls as well; it is registered like any other extension in ``conf.py``.

From September to December 2026 the site was served from a Vercel project
behind a rewrite on ``https://www.optiland.org/docs/``. Every documentation
request then also counted against the Vercel plan of the website, and the
plan's request limit made the whole website unavailable (issue #1296).
GitHub Pages has no request or deployment quota for a static site of this
size.

The workflow
------------

``.github/workflows/docs.yml`` runs:

``build``
   On every pull request that touches ``docs/**``, ``optiland/**``,
   ``optiland_gui/**``, ``pyproject.toml``, ``uv.lock``, ``.readthedocs.yaml``
   or the docs tooling, on every push to ``master`` (API pages depend on
   docstrings, so master is always rebuilt) and on manual runs. Steps: create
   the environment from ``docs/build-environment.yml`` with micromamba, build
   with ``scripts/docs/build_docs.py``, validate with
   ``scripts/docs/validate_build.py``. On ``master`` the job then uploads the
   validated HTML tree as the GitHub Pages artifact.
``deploy``
   On push to ``master`` and on manual runs from ``master``: publishes the
   artifact with ``actions/deploy-pages``, then runs
   ``scripts/docs/smoke_test.py`` against https://docs.optiland.org/ (with
   retries while the CDN refreshes). A failed build never reaches
   deployment, and a failed deployment leaves the previous site live. The
   ``docs-pages`` concurrency group stops an older run from finishing after a
   newer one.
``linkcheck`` and ``production-smoke``
   Weekly (and on manual runs): ``sphinx -b linkcheck`` for external links
   (third-party failures are reported, first-party failures are blocking) and
   a smoke test of the production site.

Pull requests get no deployment from this workflow. Read the Docs builds a
preview of every pull request from the same ``docs/conf.py``.

What blocks a deployment
------------------------

``scripts/docs/validate_build.py`` fails the build on:

- missing required pages or assets (``index.html``, ``searchindex.js``,
  ``objects.inv``, ``sitemap.xml``, ``404.html``, ``_meta/build.json``, the
  key narrative pages, the JupyterLite bundle);
- any internal ``href``/``src`` that does not resolve inside the build,
  including anchors;
- duplicate element ids on a page;
- canonical URLs or sitemap entries not rooted at the base URL;
- absolute internal links on regular pages (only the 404 page uses them);
- links to ``optiland.readthedocs.io``;
- a stale or unknown version string;
- a partial sitemap (a sign of an incremental build);
- any Sphinx warning that is not matched by
  ``scripts/docs/warnings-allowlist.txt``.

The allowlist is intentionally short and every entry carries a reason. Fix
warnings at the source; extend the allowlist only when the warning cannot be
fixed in this repository. The validator reports allowlist patterns that no
longer match so they can be removed.

One-time setup
--------------

GitHub Pages
   In the repository settings, open *Pages* and set *Source* to *GitHub
   Actions*. Set the custom domain to ``docs.optiland.org``, and turn on
   *Enforce HTTPS* when GitHub has issued the certificate. GitHub creates the
   ``github-pages`` environment and lets only ``master`` deploy to it.
DNS
   In the DNS zone of ``optiland.org`` (hosted by Vercel DNS), add the record
   ``docs CNAME optiland.github.io``. Also verify ``optiland.org`` for the
   GitHub organization (organization settings, *Pages*, *Add a domain*), so
   that no other GitHub account can claim a subdomain of it.
Website
   ``optiland/optiland-website`` redirects ``/docs`` and ``/docs/*``
   permanently to the same path on https://docs.optiland.org/, and every
   legacy ``/tutorials/*`` URL to its canonical page
   (``config/legacy-doc-redirects.json``). It needs no environment variables
   for the documentation.

Rollback
--------

Documentation content or build regression
   Revert the offending commit on ``master``. The push deploys the fixed site
   when the build passes (about 30 minutes). To restore the previous site
   without a new commit, open the last good "Docs" run of ``master`` in the
   *Actions* tab and select *Re-run all jobs*: it builds that commit again and
   deploys it.
Redirect regression on www.optiland.org
   Redeploy the website with the previous ``next.config.mjs``. The redirects
   are plain configuration.
Read the Docs fallback
   The Read the Docs project keeps building from the same ``docs/conf.py`` and
   ``docs/build-environment.yml`` and can be linked publicly again if a severe
   problem occurs.

Legacy URLs
-----------

- ``https://www.optiland.org/docs/<path>`` (the address from September to
  December 2026) redirects permanently, in one hop, to
  ``https://docs.optiland.org/<path>``.
- ``https://www.optiland.org/tutorials/<slug>`` (the former website
  tutorials) redirect permanently, in one hop, to the canonical notebook
  page; the manifest with the reason for each mapping lives in the website
  repository (``config/legacy-doc-redirects.json``) and is validated by
  ``scripts/validate-legacy-redirects.py`` there.
- After the stabilization window, configure Read the Docs redirects so that
  ``/en/latest/*`` and ``/en/stable/*`` land on ``https://docs.optiland.org/*``
  (forced exact redirects that strip the ``/en/<version>/`` prefix).

Local builds
------------

See :doc:`../contributing` for the day-to-day workflow. The CI-equivalent
commands are::

    python scripts/docs/build_docs.py --fresh
    python scripts/docs/validate_build.py docs/_build/html \
        --warnings docs/_build/warnings.log \
        --allowlist scripts/docs/warnings-allowlist.txt

On hosts where ``jupyterlite-xeus`` cannot build the WebAssembly kernel
environment (for example Windows), add ``--skip-jupyterlite`` to the build
and ``--allow-missing-jupyterlite`` to the validator. Published builds always
include JupyterLite.

Versioning
----------

https://docs.optiland.org/ follows ``master`` and is redeployed on every
merge. Versioned snapshots (``/stable/``, ``/0.6/``) are a later phase; do not
publish such paths before the deployment and redirect strategy for them
exists.
