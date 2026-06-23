$ErrorActionPreference = 'Stop'
$docPath = 'd:\code\pytorch\video_rec\report.doc'
$lines = [System.IO.File]::ReadAllLines('d:\code\pytorch\video_rec\replace_pairs.txt', [System.Text.Encoding]::UTF8)
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$doc = $word.Documents.Open($docPath)
foreach ($line in $lines) {
    if ($line -notmatch '==') { continue }
    $parts = $line -split '==', 2
    $find = $doc.Content.Find
    $find.ClearFormatting()
    $find.Text = $parts[0]
    $find.Replacement.Text = $parts[1]
    $find.Forward = $true
    $find.Wrap = 1
    [void]$find.Execute($parts[1], $false, 0, $false, $false, $false, $true, 1, $false, $parts[0], 2)
}
$doc.Save()
$doc.Close()
$word.Quit()
[System.Runtime.Interopservices.Marshal]::ReleaseComObject($word) | Out-Null
Copy-Item $docPath 'd:\code\pytorch\video_rec\report_final.doc' -Force
