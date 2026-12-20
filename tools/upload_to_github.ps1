# Upload the contents of this folder to a GitHub repository using the GitHub REST API.
# No git installation is required.
#
# Usage (PowerShell 7 or Windows PowerShell 5.1):
#   $env:GITHUB_TOKEN = '<fine-grained or classic PAT with contents:write on the target repo>'
#   pwsh -File tools/upload_to_github.ps1
#
# The token is read from the environment only; it is never written to disk or printed.
# Optional parameters: -Owner, -Repo, -Branch, -Message, -DryRun

param(
    [string]$Owner = 'yanghuahui',
    [string]$Repo = 'lvc-trust-scheduling',
    [string]$Branch = 'main',
    [string]$Message = 'Add simulation code and reprocessed results for the local-state disagreement trust study',
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$token = $env:GITHUB_TOKEN
$ApiBase = 'https://api.github.com'
$Headers = @{
    Authorization          = "Bearer $token"
    Accept                 = 'application/vnd.github+json'
    'X-GitHub-Api-Version' = '2022-11-28'
    'User-Agent'           = 'lvc-upload-script'
}

function Invoke-GitHub {
    param([string]$Method, [string]$Path, $Body = $null)
    $uri = $ApiBase + $Path
    $req = @{ Method = $Method; Uri = $uri; Headers = $Headers; UseBasicParsing = $true }
    if ($null -ne $Body) {
        $json = $Body | ConvertTo-Json -Depth 10 -Compress
        $req['Body'] = [System.Text.Encoding]::UTF8.GetBytes($json)
        $req['ContentType'] = 'application/json; charset=utf-8'
    }
    try {
        return Invoke-RestMethod @req
    } catch {
        $detail = ''
        if ($_.Exception -and $_.Exception.Response) {
            try {
                $reader = New-Object System.IO.StreamReader($_.Exception.Response.GetResponseStream())
                $detail = $reader.ReadToEnd()
            } catch { }
        }
        Write-Host ("GitHub API error during {0} {1}: {2}" -f $Method, $Path, $_.Exception.Message) -ForegroundColor Red
        if ($detail) { Write-Host $detail -ForegroundColor DarkYellow }
        throw
    }
}

$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Root = $Root.TrimEnd('\', '/')

Write-Host "Repository : $Owner/$Repo (branch $Branch)"
Write-Host "Local root : $Root"

# Enumerate files first (skip git internals and Python bytecode caches), so -DryRun works offline
$all = Get-ChildItem -LiteralPath $Root -Recurse -File | Where-Object {
    $rel = $_.FullName.Substring($Root.Length + 1).Replace('\', '/')
    -not ($rel -match '(^|/)\.git/') -and -not ($rel -match '(^|/)__pycache__/') -and ($rel -notmatch '\.pyc$')
}
$files = @($all | Sort-Object FullName)
Write-Host ("Files to upload: {0} ({1:N0} bytes)" -f $files.Count, (($files | Measure-Object Length -Sum).Sum))
if ($DryRun) {
    foreach ($f in $files) {
        Write-Host ("  {0}" -f $f.FullName.Substring($Root.Length + 1).Replace('\', '/'))
    }
    Write-Host 'Dry run only; nothing sent to GitHub.'
    exit 0
}

if (-not $token) {
    Write-Host 'ERROR: environment variable GITHUB_TOKEN is not set.' -ForegroundColor Red
    Write-Host 'Create a token with repository contents read/write access and set GITHUB_TOKEN first.'
    exit 1
}

# 1. Repository metadata
$repoInfo = Invoke-GitHub GET "/repos/$Owner/$Repo"
Write-Host ("Remote size before push: {0} KB; default branch: {1}" -f $repoInfo.size, $repoInfo.default_branch)

# 2. Existing branch tip (empty repository has none)
$parentSha = $null
$baseTree = $null
try {
    $ref = Invoke-GitHub GET "/repos/$Owner/$Repo/git/ref/heads/$Branch"
    $parentSha = $ref.object.sha
    $parentCommit = Invoke-GitHub GET "/repos/$Owner/$Repo/git/commits/$parentSha"
    $baseTree = $parentCommit.tree.sha
    Write-Host "Existing branch tip: $parentSha (new files will be added on top of its tree)"
} catch {
    Write-Host "Branch '$Branch' does not exist yet; a new root commit will be created."
}

# 4. Create blobs
$entries = New-Object System.Collections.ArrayList
$done = 0
foreach ($f in $files) {
    $rel = $f.FullName.Substring($Root.Length + 1).Replace('\', '/')
    $b64 = [Convert]::ToBase64String([System.IO.File]::ReadAllBytes($f.FullName))
    $blob = Invoke-GitHub POST "/repos/$Owner/$Repo/git/blobs" @{ content = $b64; encoding = 'base64' }
    [void]$entries.Add(@{ path = $rel; mode = '100644'; type = 'blob'; sha = $blob.sha })
    $done++
    if (($done % 20) -eq 0 -or $done -eq $files.Count) { Write-Host "  uploaded blob $done / $($files.Count)" }
}

# 5. Create tree
$treeBody = @{ tree = $entries.ToArray() }
if ($baseTree) { $treeBody['base_tree'] = $baseTree }
$tree = Invoke-GitHub POST "/repos/$Owner/$Repo/git/trees" $treeBody

# 6. Create commit
$commitBody = @{ message = $Message; tree = $tree.sha; parents = @() }
if ($parentSha) { $commitBody['parents'] = @($parentSha) }
$commit = Invoke-GitHub POST "/repos/$Owner/$Repo/git/commits" $commitBody

# 7. Create or fast-forward the branch
if ($parentSha) {
    $null = Invoke-GitHub PATCH "/repos/$Owner/$Repo/git/refs/heads/$Branch" @{ sha = $commit.sha; force = $false }
} else {
    $null = Invoke-GitHub POST "/repos/$Owner/$Repo/git/refs" @{ ref = "refs/heads/$Branch"; sha = $commit.sha }
}

Write-Host ''
Write-Host 'Upload complete.' -ForegroundColor Green
Write-Host ("Commit : {0}" -f $commit.sha)
Write-Host ("Tree   : {0}" -f $tree.sha)
Write-Host ("Repo   : https://github.com/{0}/{1}" -f $Owner, $Repo)
