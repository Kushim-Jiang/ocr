# Build the ICDAR 2027 submission.
#
#   powershell -File paper\build.ps1              # pdflatex (ASCII text)
#   powershell -File paper\build.ps1 -Clean       # remove auxiliary files
#   powershell -File paper\build.ps1 -XeLaTeX     # xelatex, for a draft with CJK text
#   powershell -File paper\build.ps1 -Watch       # rebuild on save
#
# latexmk handles the pdflatex/bibtex passes; MiKTeX may prompt once to install
# a missing package (allow it).

param(
    [string]$Target = "main.tex",
    [switch]$XeLaTeX,
    [switch]$Clean,
    [switch]$Watch
)

$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    if ($Clean) {
        latexmk -C $Target 2>&1 | Out-Null
        Get-ChildItem -File -Include *.aux, *.bbl, *.blg, *.fls, *.fdb_latexmk, *.log, *.out, *.synctex.gz |
            Remove-Item -Force -ErrorAction SilentlyContinue
        Write-Host "cleaned" -ForegroundColor Green
        return
    }

    $engine = if ($XeLaTeX) { "-xelatex" } else { "-pdf" }
    $watchArg = if ($Watch) { @("-pvc") } else { @() }

    & latexmk $engine -interaction=nonstopmode -file-line-error @watchArg $Target
    if (Test-Path ([IO.Path]::ChangeExtension($Target, ".pdf"))) {
        $pdf = Get-Item ([IO.Path]::ChangeExtension($Target, ".pdf"))
        $pages = Select-String -Path ([IO.Path]::ChangeExtension($Target, ".log")) -Pattern 'Output written on .* \((\d+) pages?'
        if ($pages) { Write-Host $pages.Matches[0].Value -ForegroundColor Cyan }
        Write-Host ("pdf: {0}  ({1:N0} bytes)" -f $pdf.FullName, $pdf.Length) -ForegroundColor Green
        Write-Host "reminder: ICDAR limit is 17 pages ALL INCLUSIVE (references count)" -ForegroundColor Yellow
    }
}
finally {
    Pop-Location
}
