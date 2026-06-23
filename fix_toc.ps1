$ErrorActionPreference = 'Stop'
$docPath = 'd:\code\pytorch\video_rec\report.doc'
$tocPath = 'd:\code\pytorch\video_rec\toc_ch4.txt'
$tocText = [System.IO.File]::ReadAllText($tocPath, [System.Text.Encoding]::UTF8).Trim()

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$doc = $word.Documents.Open($docPath)

function ParaText($p) { return ($p.Range.Text -replace '[\r\n]+$','').Trim() }

$ch4NewTitle = [string]([char]0x7B2C) + '4' + [char]0x7AE0 + ' ' + [char]0x57FA + [char]0x4E8E + [char]0x5386 + [char]0x53F2 + [char]0x4EA4 + [char]0x4E92 + [char]0x7684 + [char]0x89C6 + [char]0x9891 + [char]0x63A8 + [char]0x8350 + [char]0x7B97 + [char]0x6CD5 + [char]0x56FD + [char]0x5185 + [char]0x5916 + [char]0x7814 + [char]0x7A76 + [char]0x73B0 + [char]0x72B6
$p5 = [char]0x7B2C + '5' + [char]0x7AE0

$tocCh4 = 0
$tocCh5 = 0
for ($i = 1; $i -le $doc.Paragraphs.Count; $i++) {
    $t = ParaText $doc.Paragraphs.Item($i)
    if ($tocCh4 -eq 0 -and $t -like ($ch4NewTitle + '*')) {
        $next = ParaText $doc.Paragraphs.Item([Math]::Min($i+1, $doc.Paragraphs.Count))
        if ($next -like ($p5 + '*')) { $tocCh4 = $i; $tocCh5 = $i + 1; break }
    }
}

if ($tocCh4 -gt 0 -and $tocCh5 -gt 0) {
    $startR = $doc.Paragraphs.Item($tocCh4).Range.Start
    $endR = $doc.Paragraphs.Item($tocCh5).Range.Start
    $doc.Range($startR, $endR).Delete()
    $doc.Range($startR, $startR).Text = ($tocText -replace "`n", [char]13) + [char]13
}

$doc.Save()
$doc.Close()
$word.Quit()
[System.Runtime.Interopservices.Marshal]::ReleaseComObject($word) | Out-Null
Copy-Item $docPath 'd:\code\pytorch\video_rec\调研报告.doc' -Force
Write-Output 'TOC OK'
