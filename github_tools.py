"""
AL Business Güc Agenti — Yüngül GitHub Alətləri (sıfır əlavə paket, yalnız Python stdlib).

Gemini Automatic Function Calling (AFC) üçün hazır funksiyalar:
- Repo siyahısı, fayl siyahısı, fayl oxuma, kod axtarışı, commit tarixçəsi
- Branch yaratma, fayl yazma/yeniləmə, Pull Request açma
- Issue siyahısı, Issue yaratma, Issue/PR şərhi
- GitHub Actions workflow işə salma və status yoxlama

Təhlükəsizlik:
- Token yalnız GITHUB_TOKEN env dəyişənindən oxunur, heç vaxt cavabda qaytarılmır.
- GITHUB_ALLOW_MAIN_PUSH=false (default): agent birbaşa main/master-ə yazmır,
  əvvəlcə yeni branch açır və Pull Request təklif edir.
- GITHUB_ALLOWED_REPOS təyin edilərsə, yalnız həmin repolara icazə verilir.
"""

import base64
import json
import os
import threading
import urllib.error
import urllib.parse
import urllib.request

GITHUB_API = "https://api.github.com"
_HTTP_TIMEOUT = int(os.environ.get("GITHUB_HTTP_TIMEOUT", "15"))
_MAX_FILE_CHARS = int(os.environ.get("GITHUB_MAX_FILE_CHARS", "16000"))
_MAX_WRITE_CHARS = int(os.environ.get("GITHUB_MAX_WRITE_CHARS", "80000"))

_PROTECTED_BRANCHES = {"main", "master"}

# Cari sorğu zamanı çağırılan alətlərin qısa jurnalı (thread-local)
_trace_local = threading.local()


def reset_action_trace():
    _trace_local.actions = []


def get_action_trace() -> list[str]:
    return list(getattr(_trace_local, "actions", []))


def _record(action: str):
    if not hasattr(_trace_local, "actions"):
        _trace_local.actions = []
    if len(_trace_local.actions) < 25:
        _trace_local.actions.append(action)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _token() -> str:
    return (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()


def _default_repo() -> str:
    return (os.environ.get("GITHUB_DEFAULT_REPO") or "Al-business/al-business-g-c-agenti").strip().strip("/")


def _allowed_repos() -> set[str]:
    raw = os.environ.get("GITHUB_ALLOWED_REPOS", "").strip()
    if not raw:
        return set()
    return {item.strip().strip("/").lower() for item in raw.split(",") if item.strip()}


def _allow_main_push() -> bool:
    return _env_bool("GITHUB_ALLOW_MAIN_PUSH", False)


def is_github_configured() -> bool:
    return bool(_token())


def github_status_info() -> dict:
    allowed = sorted(_allowed_repos())
    return {
        "token_configured": is_github_configured(),
        "default_repo": _default_repo(),
        "allowed_repos": allowed or ["* (token icazələri daxilində)"],
        "allow_main_push": _allow_main_push(),
        "webhook_secret_configured": bool(os.environ.get("GITHUB_WEBHOOK_SECRET", "").strip()),
    }


def _resolve_repo(repo: str = "") -> str:
    target = (repo or _default_repo()).strip().strip("/")
    if "/" not in target:
        owner = _default_repo().split("/", 1)[0] if "/" in _default_repo() else ""
        if owner:
            target = f"{owner}/{target}"
    return target


def _check_repo_allowed(repo: str) -> str | None:
    if "/" not in repo:
        return f"Xəta: repo adı 'owner/repo' formatında olmalıdır (alındı: '{repo}')."
    allowed = _allowed_repos()
    if allowed and repo.lower() not in allowed:
        return f"Xəta: '{repo}' icazə verilən repolar siyahısında deyil (GITHUB_ALLOWED_REPOS)."
    return None


def _gh_request(method: str, path: str, payload: dict | None = None, require_auth: bool = False):
    tok = _token()
    if require_auth and not tok:
        return False, 401, "GITHUB_TOKEN təyin edilməyib. Render Environment Variables bölməsinə fine-grained PAT əlavə edin."

    url = path if path.startswith("https://") else f"{GITHUB_API}{path}"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "AL-Business-Guc-Agenti/2.0",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    data_bytes = None
    if payload is not None:
        data_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            if not raw:
                return True, resp.status, {}
            return True, resp.status, json.loads(raw)
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")[:600]
        try:
            msg = json.loads(raw).get("message", raw)
        except Exception:
            msg = raw
        return False, e.code, f"GitHub API xətası ({e.code}): {msg}"
    except Exception as e:
        return False, 0, f"GitHub bağlantı xətası: {str(e)[:250]}"


def _get_default_branch(repo: str) -> str:
    ok, _, data = _gh_request("GET", f"/repos/{repo}")
    if ok and isinstance(data, dict):
        return data.get("default_branch") or "main"
    return "main"


# ============================================================
# OXUMA ALƏTLƏRİ (Read Tools)
# ============================================================

def gh_list_repos(limit: int = 10) -> str:
    """GitHub hesabındakı repoların siyahısını qaytarır."""
    limit = max(1, min(int(limit or 10), 30))
    _record(f"gh_list_repos(limit={limit})")
    if is_github_configured():
        ok, _, data = _gh_request("GET", f"/user/repos?sort=updated&per_page={limit}")
    else:
        owner = _default_repo().split("/", 1)[0]
        ok, _, data = _gh_request("GET", f"/users/{owner}/repos?sort=updated&per_page={limit}")
    if not ok:
        return str(data)
    lines = []
    for r in data[:limit]:
        vis = "private" if r.get("private") else "public"
        lines.append(f"- {r.get('full_name')} [{vis}] (default: {r.get('default_branch')})")
    return "\n".join(lines) if lines else "Heç bir repo tapılmadı."


def gh_list_files(repo: str = "", path: str = "", branch: str = "") -> str:
    """GitHub reposundakı fayl və qovluqların siyahısını qaytarır."""
    target = _resolve_repo(repo)
    err = _check_repo_allowed(target)
    if err:
        return err
    clean_path = (path or "").strip().strip("/")
    _record(f"gh_list_files({target}, path='{clean_path}', branch='{branch}')")
    encoded = urllib.parse.quote(clean_path, safe="/")
    url = f"/repos/{target}/contents/{encoded}" if encoded else f"/repos/{target}/contents"
    if branch:
        url += f"?ref={urllib.parse.quote(branch, safe='')}"
    ok, _, data = _gh_request("GET", url)
    if not ok:
        return str(data)
    if isinstance(data, dict):
        return f"Bu bir fayldır: {data.get('path')} ({data.get('size', 0)} bytes)"
    items = [
        f"- [{item.get('type')}] {item.get('path')} ({item.get('size', 0)} bytes)"
        for item in data[:100]
    ]
    return f"Repo: {target}\n" + ("\n".join(items) if items else "Qovluq boşdur.")


def gh_read_file(path: str, repo: str = "", branch: str = "") -> str:
    """GitHub reposundan bir mətn faylını oxuyur və məzmununu + SHA dəyərini qaytarır."""
    target = _resolve_repo(repo)
    err = _check_repo_allowed(target)
    if err:
        return err
    clean_path = (path or "").strip().strip("/")
    if not clean_path:
        return "Xəta: fayl yolu boş ola bilməz."
    _record(f"gh_read_file({target}, '{clean_path}')")
    encoded = urllib.parse.quote(clean_path, safe="/")
    url = f"/repos/{target}/contents/{encoded}"
    if branch:
        url += f"?ref={urllib.parse.quote(branch, safe='')}"
    ok, _, data = _gh_request("GET", url)
    if not ok:
        return str(data)
    if not isinstance(data, dict) or data.get("type") != "file":
        return f"Xəta: '{clean_path}' fayl deyil."
    content_b64 = data.get("content", "")
    try:
        text = base64.b64decode(content_b64).decode("utf-8", errors="replace")
    except Exception:
        return "Xəta: fayl mətn kimi oxuna bilmədi (binary ola bilər)."
    truncated = ""
    if len(text) > _MAX_FILE_CHARS:
        text = text[:_MAX_FILE_CHARS]
        truncated = f"\n... [kəsildi, ilk {_MAX_FILE_CHARS} simvol göstərilir]"
    return f"Repo: {target}\nFayl: {clean_path}\nSHA: {data.get('sha')}\n---\n{text}{truncated}"


def gh_get_commits(repo: str = "", limit: int = 10, branch: str = "") -> str:
    """GitHub reposundakı son commit-lərin siyahısını qaytarır."""
    target = _resolve_repo(repo)
    err = _check_repo_allowed(target)
    if err:
        return err
    limit = max(1, min(int(limit or 10), 25))
    _record(f"gh_get_commits({target}, limit={limit})")
    url = f"/repos/{target}/commits?per_page={limit}"
    if branch:
        url += f"&sha={urllib.parse.quote(branch, safe='')}"
    ok, _, data = _gh_request("GET", url)
    if not ok:
        return str(data)
    lines = []
    for c in data[:limit]:
        sha = (c.get("sha") or "")[:7]
        msg = ((c.get("commit") or {}).get("message") or "").splitlines()[0][:100]
        author = ((c.get("commit") or {}).get("author") or {}).get("name") or "?"
        date = ((c.get("commit") or {}).get("author") or {}).get("date") or ""
        lines.append(f"- `{sha}` ({date[:10]}, {author}): {msg}")
    return f"Repo: {target}\n" + ("\n".join(lines) if lines else "Commit tapılmadı.")


def gh_search_code(query: str, repo: str = "") -> str:
    """GitHub reposu daxilində kod/mətn axtarışı edir (GITHUB_TOKEN tələb edir)."""
    target = _resolve_repo(repo)
    err = _check_repo_allowed(target)
    if err:
        return err
    q = (query or "").strip()
    if not q:
        return "Xəta: axtarış sorğusu boş ola bilməz."
    _record(f"gh_search_code({target}, '{q[:40]}')")
    full_q = urllib.parse.quote(f"{q} repo:{target}", safe="")
    ok, _, data = _gh_request("GET", f"/search/code?q={full_q}&per_page=10", require_auth=True)
    if not ok:
        return str(data)
    items = data.get("items", []) if isinstance(data, dict) else []
    if not items:
        return f"'{q}' üçün nəticə tapılmadı."
    lines = [f"- {it.get('path')} ({it.get('html_url')})" for it in items[:10]]
    return "\n".join(lines)


def gh_list_issues(repo: str = "", state: str = "open", limit: int = 10) -> str:
    """GitHub reposundakı issue və PR siyahısını qaytarır."""
    target = _resolve_repo(repo)
    err = _check_repo_allowed(target)
    if err:
        return err
    state = state if state in ("open", "closed", "all") else "open"
    limit = max(1, min(int(limit or 10), 25))
    _record(f"gh_list_issues({target}, state={state})")
    ok, _, data = _gh_request("GET", f"/repos/{target}/issues?state={state}&per_page={limit}")
    if not ok:
        return str(data)
    lines = []
    for it in data[:limit]:
        kind = "PR" if "pull_request" in it else "Issue"
        lines.append(f"- #{it.get('number')} [{kind}/{it.get('state')}] {it.get('title')}")
    return "\n".join(lines) if lines else "Heç bir issue/PR tapılmadı."


def gh_list_workflow_runs(repo: str = "", limit: int = 5) -> str:
    """GitHub Actions workflow icralarının son statusunu qaytarır."""
    target = _resolve_repo(repo)
    err = _check_repo_allowed(target)
    if err:
        return err
    limit = max(1, min(int(limit or 5), 15))
    _record(f"gh_list_workflow_runs({target})")
    ok, _, data = _gh_request("GET", f"/repos/{target}/actions/runs?per_page={limit}")
    if not ok:
        return str(data)
    runs = data.get("workflow_runs", []) if isinstance(data, dict) else []
    if not runs:
        return "Workflow icrası tapılmadı."
    lines = [
        f"- #{r.get('run_number')} {r.get('name')} [{r.get('status')}/{r.get('conclusion')}] branch={r.get('head_branch')}"
        for r in runs[:limit]
    ]
    return "\n".join(lines)


# ============================================================
# YAZMA VƏ İCRA ALƏTLƏRİ (Write Tools — GITHUB_TOKEN lazımdır)
# ============================================================

def gh_create_branch(new_branch: str, from_branch: str = "", repo: str = "") -> str:
    """GitHub reposunda yeni branch yaradır (məsələn: agent/fix-bug)."""
    target = _resolve_repo(repo)
    err = _check_repo_allowed(target)
    if err:
        return err
    new_branch = (new_branch or "").strip().strip("/")
    if not new_branch or " " in new_branch:
        return "Xəta: düzgün branch adı yazın (boşluqsuz, məs: agent/fix-1)."
    base = (from_branch or "").strip() or _get_default_branch(target)
    _record(f"gh_create_branch({target}, '{new_branch}' from '{base}')")
    ok, _, ref_data = _gh_request(
        "GET",
        f"/repos/{target}/git/ref/heads/{urllib.parse.quote(base, safe='/')}",
        require_auth=True,
    )
    if not ok:
        return str(ref_data)
    base_sha = (ref_data.get("object") or {}).get("sha")
    if not base_sha:
        return "Xəta: baza branch SHA tapılmadı."
    ok2, code, created = _gh_request(
        "POST",
        f"/repos/{target}/git/refs",
        payload={"ref": f"refs/heads/{new_branch}", "sha": base_sha},
        require_auth=True,
    )
    if not ok2:
        if code == 422:
            return f"Branch '{new_branch}' artıq mövcuddur."
        return str(created)
    return f"✅ Branch yaradıldı: `{new_branch}` (baza: `{base}`, sha: `{base_sha[:7]}`)."


def gh_write_file(path: str, content: str, commit_message: str, branch: str = "", repo: str = "") -> str:
    """GitHub reposunda fayl yaradır və ya yeniləyir. Təhlükəsizlik üçün default olaraq main/master yerinə ayrı branch istifadə edir."""
    target = _resolve_repo(repo)
    err = _check_repo_allowed(target)
    if err:
        return err
    clean_path = (path or "").strip().strip("/")
    if not clean_path or ".." in clean_path.split("/"):
        return "Xəta: etibarsız fayl yolu."
    if len(content or "") > _MAX_WRITE_CHARS:
        return f"Xəta: fayl çox böyükdür (maks {_MAX_WRITE_CHARS} simvol)."
    commit_message = (commit_message or f"Update {clean_path}").strip()[:150]
    default_branch = _get_default_branch(target)
    target_branch = (branch or "").strip() or default_branch

    if target_branch in (_PROTECTED_BRANCHES | {default_branch}) and not _allow_main_push():
        return (
            f"Təhlükəsizlik qoruması: '{target_branch}' qorunan əsas branch-dır. "
            f"Əvvəlcə gh_create_branch ilə yeni branch yarat (məs: agent/update-{clean_path.split('/')[-1].replace('.', '-')}), "
            f"sonra faylı həmin branch-a yaz və gh_open_pull_request ilə Pull Request aç."
        )

    _record(f"gh_write_file({target}, '{clean_path}', branch='{target_branch}')")
    encoded = urllib.parse.quote(clean_path, safe="/")
    existing_sha = None
    ok_get, _, existing = _gh_request(
        "GET",
        f"/repos/{target}/contents/{encoded}?ref={urllib.parse.quote(target_branch, safe='')}",
        require_auth=True,
    )
    if ok_get and isinstance(existing, dict) and existing.get("type") == "file":
        existing_sha = existing.get("sha")

    payload = {
        "message": commit_message,
        "content": base64.b64encode((content or "").encode("utf-8")).decode("ascii"),
        "branch": target_branch,
    }
    if existing_sha:
        payload["sha"] = existing_sha

    ok_put, _, res = _gh_request("PUT", f"/repos/{target}/contents/{encoded}", payload=payload, require_auth=True)
    if not ok_put:
        return str(res)
    commit_sha = ((res.get("commit") or {}).get("sha") or "")[:7]
    html_url = (res.get("content") or {}).get("html_url") or ""
    action = "yeniləndi" if existing_sha else "yaradıldı"
    return f"✅ Fayl {action}: `{clean_path}` (branch: `{target_branch}`, commit: `{commit_sha}`)\n{html_url}"


def gh_open_pull_request(title: str, head_branch: str, body: str = "", base_branch: str = "", repo: str = "") -> str:
    """GitHub reposunda Pull Request açır."""
    target = _resolve_repo(repo)
    err = _check_repo_allowed(target)
    if err:
        return err
    title = (title or "").strip()[:150]
    head_branch = (head_branch or "").strip()
    if not title or not head_branch:
        return "Xəta: title və head_branch boş ola bilməz."
    base = (base_branch or "").strip() or _get_default_branch(target)
    _record(f"gh_open_pull_request({target}, '{head_branch}' -> '{base}')")
    ok, _, res = _gh_request(
        "POST",
        f"/repos/{target}/pulls",
        payload={"title": title, "head": head_branch, "base": base, "body": (body or "")[:4000]},
        require_auth=True,
    )
    if not ok:
        return str(res)
    return f"✅ Pull Request açıldı: #{res.get('number')} — {res.get('title')}\n{res.get('html_url')}"


def gh_create_issue(title: str, body: str, repo: str = "") -> str:
    """GitHub reposunda yeni Issue yaradır."""
    target = _resolve_repo(repo)
    err = _check_repo_allowed(target)
    if err:
        return err
    title = (title or "").strip()[:150]
    if not title:
        return "Xəta: issue başlığı boş ola bilməz."
    _record(f"gh_create_issue({target}, '{title[:40]}')")
    ok, _, res = _gh_request(
        "POST",
        f"/repos/{target}/issues",
        payload={"title": title, "body": (body or "")[:4000]},
        require_auth=True,
    )
    if not ok:
        return str(res)
    return f"✅ Issue yaradıldı: #{res.get('number')} — {res.get('title')}\n{res.get('html_url')}"


def gh_comment_issue(issue_number: int, body: str, repo: str = "") -> str:
    """GitHub Issue və ya Pull Request-ə şərh əlavə edir."""
    target = _resolve_repo(repo)
    err = _check_repo_allowed(target)
    if err:
        return err
    if not body or not str(body).strip():
        return "Xəta: şərh mətni boş ola bilməz."
    _record(f"gh_comment_issue({target}, #{issue_number})")
    ok, _, res = _gh_request(
        "POST",
        f"/repos/{target}/issues/{int(issue_number)}/comments",
        payload={"body": str(body).strip()[:4000]},
        require_auth=True,
    )
    if not ok:
        return str(res)
    return f"✅ Şərh əlavə edildi (#{issue_number}): {res.get('html_url')}"


def gh_trigger_workflow(workflow_id: str, ref: str = "", repo: str = "") -> str:
    """GitHub Actions workflow-nu (məs: ci.yml) işə salır (workflow_dispatch dəstəkləməlidir)."""
    target = _resolve_repo(repo)
    err = _check_repo_allowed(target)
    if err:
        return err
    wf = (workflow_id or "").strip()
    if not wf:
        return "Xəta: workflow fayl adı və ya ID boş ola bilməz (məs: test.yml)."
    branch = (ref or "").strip() or _get_default_branch(target)
    _record(f"gh_trigger_workflow({target}, '{wf}', ref='{branch}')")
    ok, _, res = _gh_request(
        "POST",
        f"/repos/{target}/actions/workflows/{urllib.parse.quote(wf, safe='')}/dispatches",
        payload={"ref": branch},
        require_auth=True,
    )
    if not ok:
        return str(res)
    return f"✅ Workflow işə salındı: `{wf}` (branch: `{branch}`)."


def get_agent_tools() -> list:
    """Gemini AFC-yə veriləcək bütün GitHub alətləri."""
    read_tools = [
        gh_list_repos,
        gh_list_files,
        gh_read_file,
        gh_get_commits,
        gh_list_issues,
        gh_list_workflow_runs,
    ]
    if is_github_configured():
        return read_tools + [
            gh_search_code,
            gh_create_branch,
            gh_write_file,
            gh_open_pull_request,
            gh_create_issue,
            gh_comment_issue,
            gh_trigger_workflow,
        ]
    return read_tools
