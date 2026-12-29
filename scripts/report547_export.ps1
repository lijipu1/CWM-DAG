param(
    [Parameter(Mandatory=$true)][string]$Chapter,
    [Parameter(Mandatory=$true)][string]$Report,
    [Parameter(Mandatory=$true)][string]$ReportPreview
)
$ErrorActionPreference = 'Stop'
$chapterAbsolute = (Resolve-Path -LiteralPath $Chapter).Path
$reportAbsolute = (Resolve-Path -LiteralPath $Report).Path
$previewAbsolute = [System.IO.Path]::GetFullPath($ReportPreview)
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$doc = $null
try {
    $doc = $word.Documents.Open($chapterAbsolute, $false, $true)
    $doc.ExportAsFixedFormat([System.IO.Path]::ChangeExtension($chapterAbsolute, '.pdf'), 17)
    $chapterPages = $doc.ComputeStatistics(2)
    $doc.Close(0)
    $doc = $word.Documents.Open($reportAbsolute, $false, $true)
    $doc.PrintRevisions = $false
    # Existing tracked revisions change pagination between Word's Range.Information
    # and final-view PDF export. Export all pages, then locate actual PDF headings.
    $doc.ExportAsFixedFormat($previewAbsolute + '.full.pdf', 17, $false, 0, 0)
    Write-Output (@{chapter_pages=$chapterPages;export_mode='whole_document_then_pdf_heading_selection';report_opened_successfully=$true} | ConvertTo-Json -Compress)
    $doc.Close(0)
    $doc=$null
} finally {
    if ($null -ne $doc) { $doc.Close(0) }
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
