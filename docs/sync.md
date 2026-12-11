# Sync: import from S3 and Google Drive

`agentdocs sync` mirrors files that already live somewhere else into a
directory of the drive, so agents can search and grep them like everything
else. Run it once to import, or on a schedule to keep the copy fresh.

```bash
agentdocs sync s3://acme-docs/handbook --to /handbook
agentdocs sync gdrive://1AbCdEfGhIjKlMnOpQrStUvWxYz --to /team-drive --delete
agentdocs sync "https://drive.google.com/drive/folders/1AbCdEf..." --every 15
```

```text
  + /handbook/onboarding.md
  ~ /handbook/policies/travel.md
  - /handbook/old-plan.md
1 added, 1 updated, 12 unchanged, 1 deleted
```

## How it behaves

- **Incremental.** Every source reports a fingerprint per file (an S3 ETag, a
  Drive checksum or version). Files whose fingerprint has not changed are not
  downloaded again, so a repeat run over an unchanged source costs one listing.
- **One-way.** The source is only ever read. Edits made in agentDocs to a
  mirrored file are overwritten the next time that file changes at the source.
- **Careful with your files.** A sync remembers which files it created (in the
  file's metadata, `sync_source` and `sync_etag`). If a target path is already
  taken by a file that came from somewhere else, the sync reports it and leaves
  it alone; pass `--overwrite` to replace it.
- **`--delete`** removes files this source created earlier that no longer exist
  there. It never removes anything else, and it removes nothing at all when the
  source lists zero files or the listing fails half way: that is far more often
  a wrong URL or lost permissions than a folder that was really emptied.
- **`--dry-run`** prints what would happen and changes nothing.
- One unreadable file does not stop the run. It is listed with `!`, and the
  command exits with status 1.
- Files larger than `AGENTDOCS_MAX_FILE_MB` are skipped (`?`).

| Option | Meaning |
|---|---|
| `--to DIR` | Directory in the drive to mirror into. Default `/`. |
| `--delete` | Remove files that this source created and that are gone there. |
| `--overwrite` | Replace existing files that this sync did not create. |
| `--dry-run` | Show what would change. |
| `--every MINUTES` | Keep running and sync again at this interval. |

To sync into another workspace, name it before the command:
`agentdocs --workspace support sync s3://acme-support --to /`.

## Where to run it

`sync` writes straight to the index and blob store, so run it with the same
`AGENTDOCS_*` settings as the server (it refuses `--url`). A running server
sees the new files immediately; no restart is needed.

```bash
# same machine as `agentdocs serve`
agentdocs sync s3://acme-docs --to /acme

# Docker Compose
docker compose exec agentdocs agentdocs sync s3://acme-docs --to /acme

# on a schedule: either keep one process running...
agentdocs sync s3://acme-docs --to /acme --delete --every 15
# ...or let cron start it
*/15 * * * *  agentdocs sync s3://acme-docs --to /acme --delete
```

## S3 and S3-compatible storage

```bash
pip install "agentdocs-server[s3] @ git+https://github.com/ccomkhj/agentDocs"
agentdocs sync s3://bucket/optional/prefix --to /somewhere
```

Credentials and region come from the usual AWS settings (environment
variables, `~/.aws`, an instance or task role). The identity needs
`s3:ListBucket` on the bucket and `s3:GetObject` on the objects. For
Cloudflare R2, MinIO, Google Cloud Storage and other S3-compatible services set
`AGENTDOCS_S3_ENDPOINT` (or `AWS_ENDPOINT_URL`).

Keys become paths: `s3://bucket/handbook/policies/travel.md` synced with
`s3://bucket/handbook --to /hb` lands at `/hb/policies/travel.md`.

## Google Drive

```bash
pip install "agentdocs-server[gdrive] @ git+https://github.com/ccomkhj/agentDocs"
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json
agentdocs sync gdrive://<folder-id> --to /team-drive
```

The folder id is the last part of the folder's address,
`https://drive.google.com/drive/folders/<folder-id>`; the whole address works
as the source too. Folders in shared drives work the same way. Subfolders are
followed.

**Credentials with a service account** (recommended for a server):

1. In the Google Cloud console, pick or create a project and enable the
   **Google Drive API**.
2. Create a service account and download a JSON key for it.
3. Share the Drive folder with the service account's e-mail address
   (`...@....iam.gserviceaccount.com`) as a *Viewer*.
4. Point `GOOGLE_APPLICATION_CREDENTIALS` at the key file.

agentDocs only ever asks for the read-only scope
(`https://www.googleapis.com/auth/drive.readonly`).

**Credentials with an access token** (for a quick try, no extra package):
set `AGENTDOCS_GDRIVE_TOKEN` to an OAuth access token that carries a Drive read
scope. Such tokens expire after about an hour.

Any other [Application Default Credentials](https://cloud.google.com/docs/authentication/application-default-credentials)
that carry a Drive read scope are picked up as well.

**What is imported**

| In Drive | In agentDocs |
|---|---|
| PDF, Office files, text, code, ... | The file as it is. |
| Google Docs | Exported as Markdown (`Name.md`), so headings become search context. |
| Google Sheets | Exported as `Name.xlsx`; every sheet becomes searchable text. |
| Google Slides | Exported as `Name.pptx`. |
| Forms, Drawings, Sites, shortcuts, ... | Skipped, and listed with `?`. |

Drive allows names that a file system does not: a `/` in a name becomes `_`,
and when two items in one folder share a name, the second one gets part of its
Drive id appended (`notes (1a2B3c4D).txt`). Google limits exports of native
documents to 10 MB; larger ones are reported as failed.

> The Google Drive connector is new. It is covered by tests against the
> documented shape of the Drive v3 API; if it misbehaves with your Drive,
> please open an issue.

## From Python

```python
import agentdocs
from agentdocs.sync import sync

drive = agentdocs.open("./my-drive")
report = sync(drive, "s3://acme-docs/handbook", "/handbook", delete=True)
print(report.summary(), report.failed)
```

## Adding a source

A source is one small class: list the files, give each a fingerprint and a way
to fetch its bytes.

```python
from agentdocs.sync import RemoteFile, Source, sync


class WikiSource(Source):
    id = "wiki://engineering"  # stored with every file this source creates

    def iter_files(self):
        for page in wiki.pages("engineering"):
            yield RemoteFile(
                path=f"{page.slug}.md",  # relative to the sync destination
                etag=page.revision,  # changes when the content changes
                fetch=lambda page=page: page.markdown().encode(),
            )


sync(drive, WikiSource(), "/wiki", delete=True)
```

To make it available to `agentdocs sync <url>`, add its URL scheme to
`open_source` in `src/agentdocs/sync/__init__.py`.
