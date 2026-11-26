param([string]$DocumentPath, [string]$OutputPath)
$ErrorActionPreference = 'Stop'
$taskDocPath = (Resolve-Path -LiteralPath $DocumentPath).Path
$taskPdfPath = [System.IO.Path]::GetFullPath($OutputPath)
[System.IO.Directory]::CreateDirectory([System.IO.Path]::GetDirectoryName($taskPdfPath)) | Out-Null
$reportWord = New-Object -ComObject Word.Application
$reportDoc = $null
try {
    $reportWord.Visible = $false
    $reportWord.DisplayAlerts = 0
    $reportDoc = $reportWord.Documents.Open($taskDocPath, $false, $false)
    $reportDoc.Repaginate()
    $reportDoc.Fields.Update() | Out-Null
    foreach ($toc in $reportDoc.TablesOfContents) {
        $toc.Update()
        $toc.Range.Font.Name = 'Times New Roman'
        $toc.Range.Font.Size = 10.5
        $toc.Range.Font.Color = 0
        $toc.Range.ParagraphFormat.SpaceBefore = 0
        $toc.Range.ParagraphFormat.SpaceAfter = 0
        $toc.Range.ParagraphFormat.LineSpacingRule = 0
    }
    $reportDoc.Repaginate()
    foreach ($toc in $reportDoc.TablesOfContents) { $toc.UpdatePageNumbers() }
    $reportDoc.Save()
    $reportDoc.ExportAsFixedFormat($taskPdfPath, 17)
    Write-Output ('Pages: ' + $reportDoc.ComputeStatistics(2))
    Write-Output ('QA PDF: ' + $taskPdfPath)
} finally {
    if ($null -ne $reportDoc) { $reportDoc.Close(0); [System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($reportDoc) | Out-Null }
    $reportWord.Quit()
    [System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($reportWord) | Out-Null
}
