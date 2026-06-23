$ErrorActionPreference = 'Stop'
$docPath = 'd:\code\pytorch\video_rec\report.doc'
$newCh4Path = 'd:\code\pytorch\video_rec\ch4_refs.txt'
$newCh4Text = [System.IO.File]::ReadAllText($newCh4Path, [System.Text.Encoding]::UTF8)

$refMarker = [char]0x53C2 + [char]0x8003 + [char]0x6587 + [char]0x732E
$refIdx = $newCh4Text.IndexOf($refMarker)
$ch4Body = $newCh4Text.Substring(0, $refIdx).Trim()
$refBody = $newCh4Text.Substring($refIdx).Trim()

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$doc = $word.Documents.Open($docPath)

$ch4NewTitle = [string]([char]0x7B2C) + '4' + [char]0x7AE0 + ' ' + [char]0x57FA + [char]0x4E8E + [char]0x5386 + [char]0x53F2 + [char]0x4EA4 + [char]0x4E92 + [char]0x7684 + [char]0x89C6 + [char]0x9891 + [char]0x63A8 + [char]0x8350 + [char]0x7B97 + [char]0x6CD5 + [char]0x56FD + [char]0x5185 + [char]0x5916 + [char]0x7814 + [char]0x7A76 + [char]0x73B0 + [char]0x72B6
$ch5Prefix = [string]([char]0x7B2C) + '5' + [char]0x7AE0
$ch6Prefix = [string]([char]0x7B2C) + '6' + [char]0x7AE0
$pagePrefix = [string]([char]0x7B2C) + '4' + [char]0x9875

$ch4Para = $null
$ch5Para = $null
$ch6Para = $null
$pagePara = $null

for ($i = 1; $i -le $doc.Paragraphs.Count; $i++) {
    $p = $doc.Paragraphs.Item($i)
    $t = ($p.Range.Text -replace '[\r\n]+$','').Trim()
    if ($null -eq $ch4Para -and $t -like ($ch4NewTitle + '*')) { $ch4Para = $p; continue }
    if ($null -eq $ch4Para -and $t -like ('*' + [char]0x7B2C + '4' + [char]0x7AE0 + '*')) { $ch4Para = $p; continue }
    if ($null -ne $ch4Para -and $null -eq $ch5Para -and $t -like ($ch5Prefix + '*')) { $ch5Para = $p; break }
}

if ($null -eq $ch4Para -or $null -eq $ch5Para) { throw 'Chapter paragraphs not found' }

$ch4Para.Range.Text = $ch4NewTitle + [char]13
$insertPoint = $ch4Para.Range.End
$delRange = $doc.Range($insertPoint, $ch5Para.Range.Start)
$delRange.Delete()

$bodyOnly = $ch4Body
if ($bodyOnly.StartsWith($ch4NewTitle)) { $bodyOnly = $bodyOnly.Substring($ch4NewTitle.Length).Trim() }
$insRange = $doc.Range($insertPoint, $insertPoint)
$insRange.Text = [char]13 + $bodyOnly + ([char]13 + [char]13)

for ($i = 1; $i -le $doc.Paragraphs.Count; $i++) {
    $p = $doc.Paragraphs.Item($i)
    $t = ($p.Range.Text -replace '[\r\n]+$','').Trim()
    if ($t -like ($ch6Prefix + '*')) { $ch6Para = $p }
    if ($t -like ($pagePrefix + '*')) { $pagePara = $p; break }
}

$refExists = $false
for ($i = 1; $i -le $doc.Paragraphs.Count; $i++) {
    $t = ($doc.Paragraphs.Item($i).Range.Text -replace '[\r\n]+$','').Trim()
    if ($t -eq $refMarker) { $refExists = $true; break }
}

if (-not $refExists) {
    if ($null -ne $pagePara) {
        $pagePara.Range.InsertBefore(($refBody + [char]13 + [char]13))
    } elseif ($null -ne $ch6Para) {
        $last = $ch6Para.Range.End
        for ($j = $i; $j -le $doc.Paragraphs.Count; $j++) {
            $t2 = ($doc.Paragraphs.Item($j).Range.Text -replace '[\r\n]+$','').Trim()
            if ($t2 -like ($ch5Prefix + '*')) { break }
        }
        $doc.Range($doc.Content.End - 1, $doc.Content.End - 1).InsertBefore([char]13 + [char]13 + $refBody)
    } else {
        $doc.Content.InsertAfter([char]13 + [char]13 + $refBody)
    }
}

$doc.Save()
$doc.Close()
$word.Quit()
[System.Runtime.Interopservices.Marshal]::ReleaseComObject($word) | Out-Null
Copy-Item $docPath 'd:\code\pytorch\video_rec\调研报告.doc' -Force
Write-Output 'OK'
