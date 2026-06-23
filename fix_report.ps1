$ErrorActionPreference = 'Stop'
$docPath = 'd:\code\pytorch\video_rec\report.doc'
$tocPath = 'd:\code\pytorch\video_rec\toc_ch4.txt'
$newCh4Path = 'd:\code\pytorch\video_rec\ch4_refs.txt'
$tocText = [System.IO.File]::ReadAllText($tocPath, [System.Text.Encoding]::UTF8).Trim()
$newCh4Text = [System.IO.File]::ReadAllText($newCh4Path, [System.Text.Encoding]::UTF8)
$refMarker = [char]0x53C2 + [char]0x8003 + [char]0x6587 + [char]0x732E
$refIdx = $newCh4Text.IndexOf($refMarker)
$ch4Body = $newCh4Text.Substring(0, $refIdx).Trim()
$refBody = $newCh4Text.Substring($refIdx).Trim()

$markers = [System.IO.File]::ReadAllLines('d:\code\pytorch\video_rec\markers.txt', [System.Text.Encoding]::UTF8)
$oldTitleMarker = $markers[0]
$misStartMarker = $markers[1]

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$doc = $word.Documents.Open($docPath)

function ParaText($p) { return ($p.Range.Text -replace '[\r\n]+$','').Trim() }
function FindPara([string]$pattern) {
    for ($i = 1; $i -le $doc.Paragraphs.Count; $i++) {
        $t = ParaText $doc.Paragraphs.Item($i)
        if ($t -match $pattern) { return $i }
    }
    return 0
}

function FindBodyCh5() {
    $p5 = [char]0x7B2C + '5' + [char]0x7AE0
    for ($i = 1; $i -le $doc.Paragraphs.Count; $i++) {
        $t = ParaText $doc.Paragraphs.Item($i)
        if ($t -like ($p5 + '*') -and $t -notmatch '\t') { return $i }
    }
    return 0
}

$ch4NewTitle = [string]([char]0x7B2C) + '4' + [char]0x7AE0 + ' ' + [char]0x57FA + [char]0x4E8E + [char]0x5386 + [char]0x53F2 + [char]0x4EA4 + [char]0x4E92 + [char]0x7684 + [char]0x89C6 + [char]0x9891 + [char]0x63A8 + [char]0x8350 + [char]0x7B97 + [char]0x6CD5 + [char]0x56FD + [char]0x5185 + [char]0x5916 + [char]0x7814 + [char]0x7A76 + [char]0x73B0 + [char]0x72B6

# 1) Replace body chapter 4 (old title contains unique substring)
$oldBodyCh4 = FindPara ([regex]::Escape($oldTitleMarker))
$bodyCh5 = FindBodyCh5
if ($oldBodyCh4 -eq 0 -or $bodyCh5 -eq 0) { throw 'Body chapter not found' }

$ch4Para = $doc.Paragraphs.Item($oldBodyCh4)
$ch5Para = $doc.Paragraphs.Item($bodyCh5)
$ch4Para.Range.Text = $ch4NewTitle + [char]13
$insertPoint = $ch4Para.Range.End
$doc.Range($insertPoint, $ch5Para.Range.Start).Delete()
$bodyOnly = $ch4Body
if ($bodyOnly.StartsWith($ch4NewTitle)) { $bodyOnly = $bodyOnly.Substring($ch4NewTitle.Length).Trim() }
$doc.Range($insertPoint, $insertPoint).Text = [char]13 + $bodyOnly + ([char]13 + [char]13)

# 2) Remove misplaced TOC block
$misStart = FindPara ([regex]::Escape($misStartMarker))
$misEnd = 0
for ($i = 1; $i -le $doc.Paragraphs.Count; $i++) {
    $t = ParaText $doc.Paragraphs.Item($i)
    if ($t -like ('*' + [char]0x7B2C + '5' + [char]0x7AE0 + '*') -and $t -match "`t6") { $misEnd = $i; break }
}
if ($misEnd -eq 0) {
    for ($i = 1; $i -le $doc.Paragraphs.Count; $i++) {
        $t = ParaText $doc.Paragraphs.Item($i)
        if ($t -like ('*' + [char]0x7B2C + '5' + [char]0x7AE0 + '*') -and $t -match '\t') { $misEnd = $i; break }
    }
}
if ($misStart -gt 0 -and $misEnd -gt $misStart) {
    $startR = $doc.Paragraphs.Item($misStart - 2).Range.Start
    $endR = $doc.Paragraphs.Item($misEnd).Range.Start
    $doc.Range($startR, $endR).Delete()
}

# 3) Fix TOC chapter 4 block
$tocCh4 = 0
for ($i = 1; $i -le $doc.Paragraphs.Count; $i++) {
    $t = ParaText $doc.Paragraphs.Item($i)
    if ($t -like ($ch4NewTitle + '*') -and $t -match '\t') { $tocCh4 = $i; break }
}
if ($tocCh4 -eq 0) {
    for ($i = 1; $i -le $doc.Paragraphs.Count; $i++) {
        $t = ParaText $doc.Paragraphs.Item($i)
        if ($t -like ('*' + [char]0x7B2C + '4' + [char]0x7AE0 + '*') -and $t -match '\t') { $tocCh4 = $i; break }
    }
}
if ($tocCh4 -gt 0) {
    $nextCh5 = 0
    for ($i = $tocCh4 + 1; $i -le $doc.Paragraphs.Count; $i++) {
        $t = ParaText $doc.Paragraphs.Item($i)
        if ($t -like ('*' + [char]0x7B2C + '5' + [char]0x7AE0 + '*') -and $t -match '\t') { $nextCh5 = $i; break }
    }
    if ($nextCh5 -eq 0) {
        for ($i = $tocCh4 + 1; $i -le $doc.Paragraphs.Count; $i++) {
            $t = ParaText $doc.Paragraphs.Item($i)
            if ($t -like ('*' + [char]0x7B2C + '5' + [char]0x7AE0 + '*')) { $nextCh5 = $i; break }
        }
    }
    $startR = $doc.Paragraphs.Item($tocCh4).Range.Start
    $endR = $doc.Paragraphs.Item($nextCh5).Range.Start
    $doc.Range($startR, $endR).Delete()
    $doc.Range($startR, $startR).Text = ($tocText -replace "`n", [char]13) + [char]13
}

# 4) References once
$refCount = 0
for ($i = 1; $i -le $doc.Paragraphs.Count; $i++) {
    if ((ParaText $doc.Paragraphs.Item($i)) -eq $refMarker) { $refCount++ }
}
if ($refCount -eq 0) {
    $doc.Content.InsertAfter([char]13 + [char]13 + $refBody)
}

$doc.Save()
$doc.Close()
$word.Quit()
[System.Runtime.Interopservices.Marshal]::ReleaseComObject($word) | Out-Null
Copy-Item $docPath 'd:\code\pytorch\video_rec\调研报告.doc' -Force
Write-Output 'OK'
