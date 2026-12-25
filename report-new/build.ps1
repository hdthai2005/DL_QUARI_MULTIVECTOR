[CmdletBinding()]
param(
    [string] $SourceDirectory = $PSScriptRoot,
    [string] $OutputDirectory = (Join-Path (Split-Path -Parent $PSScriptRoot) 'output/pdf'),
    [string] $Bundle,
    [switch] $OnlyCached
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

$source = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($SourceDirectory)
$output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory)
if (-not $env:TECTONIC_CACHE_DIR) {
    $env:TECTONIC_CACHE_DIR = Join-Path (Split-Path -Parent $PSScriptRoot) '.work/tectonic-cache'
}
$null = New-Item -ItemType Directory -Path $output -Force
$latest = Join-Path $output 'hanoi-rent-insight-latest.pdf'
$log = Join-Path $output 'build.log'
$status = Join-Path $output 'build-status.txt'
$stageName = '.hanoi-rent-build-' + [Guid]::NewGuid().ToString('N')
$stage = Join-Path $output $stageName
$hanoi = [TimeSpan]::FromHours(7)
$attempt = [DateTimeOffset]::UtcNow.ToOffset($hanoi)

function Write-BuildStatus([string] $Result, [string] $Detail) {
    $lastSuccess = 'No successful PDF in this output folder'
    if (Test-Path -LiteralPath $latest -PathType Leaf) {
        $written = [DateTimeOffset]::new((Get-Item -LiteralPath $latest).LastWriteTimeUtc)
        $lastSuccess = $written.ToOffset($hanoi).ToString('yyyy-MM-dd HH:mm:ss zzz')
    }
    @(
        "Status: $Result"
        "Last attempt (Hanoi): $($attempt.ToString('yyyy-MM-dd HH:mm:ss zzz'))"
        "Last successful PDF (Hanoi): $lastSuccess"
        "PDF: $latest"
        "Log: $log"
        "Detail: $Detail"
    ) | Set-Content -LiteralPath $status -Encoding utf8
}

Set-Content -LiteralPath $log -Encoding utf8 -Value "Build started at $($attempt.ToString('o')) from $source"
$published = $false
try {
    if (-not (Test-Path -LiteralPath (Join-Path $source 'main.tex') -PathType Leaf)) {
        throw "Could not find main.tex in $source."
    }
    $tectonic = Get-Command tectonic -CommandType Application
    $pdfinfo = Get-Command pdfinfo -CommandType Application
    $null = New-Item -ItemType Directory -Path $stage
    $argsList = @('-X', 'compile', '--untrusted', '--keep-logs', '--outdir', $stage)
    if ($Bundle) {
        $argsList += @('--bundle', $Bundle)
    }
    if ($OnlyCached) {
        $argsList += '--only-cached'
    }
    $argsList += 'main.tex'

    Push-Location -LiteralPath $source
    try {
        & $tectonic.Source @argsList *>> $log
        $compileExit = $LASTEXITCODE
    } finally {
        Pop-Location
    }

    $texLog = Join-Path $stage 'main.log'
    if (Test-Path -LiteralPath $texLog -PathType Leaf) {
        Add-Content -LiteralPath $log -Encoding utf8 -Value "`n--- final TeX log ---"
        Get-Content -LiteralPath $texLog | Add-Content -LiteralPath $log -Encoding utf8
    }
    if ($compileExit -ne 0) {
        throw "Tectonic exited with code $compileExit."
    }

    $candidate = Join-Path $stage 'main.pdf'
    if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
        throw 'Tectonic did not produce a PDF.'
    }
    $info = & $pdfinfo.Source $candidate 2>&1
    $checkExit = $LASTEXITCODE
    Add-Content -LiteralPath $log -Encoding utf8 -Value "`n--- PDF validation ---"
    $info | Add-Content -LiteralPath $log -Encoding utf8
    if ($checkExit -ne 0 -or (($info -join "`n") -notmatch '(?m)^Pages:\s+[1-9]\d*\s*$')) {
        throw 'The staged PDF did not pass validation.'
    }

    if (Test-Path -LiteralPath $latest -PathType Leaf) {
        [IO.File]::Replace($candidate, $latest, (Join-Path $stage 'previous.pdf'))
    } else {
        [IO.File]::Move($candidate, $latest)
    }
    $published = $true
    Write-BuildStatus 'Success' 'Compiled and validated the latest PDF.'
    Write-Output $latest
} catch {
    Add-Content -LiteralPath $log -Encoding utf8 -Value $_.Exception.Message
    if ($published) {
        Write-Error "Published the PDF but could not write the build status. See $log" -ErrorAction Continue
    } else {
        Write-BuildStatus 'Failed' $_.Exception.Message
        Write-Error "Build failed. See $log" -ErrorAction Continue
    }
    exit 1
} finally {
    if (Test-Path -LiteralPath $stage -PathType Container) {
        $resolvedStage = (Resolve-Path -LiteralPath $stage).ProviderPath
        $resolvedOutput = (Resolve-Path -LiteralPath $output).ProviderPath
        $stageParent = Split-Path -Parent $resolvedStage
        if ($stageParent -eq $resolvedOutput -and (Split-Path -Leaf $resolvedStage) -eq $stageName) {
            Remove-Item -LiteralPath $resolvedStage -Recurse -Force
        }
    }
}
