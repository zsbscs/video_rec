$ErrorActionPreference = 'Stop'
$docPath = 'd:\code\pytorch\video_rec\report.doc'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$doc = $word.Documents.Open($docPath)

function ParaText($p) { return ($p.Range.Text -replace '[\r\n]+$','').Trim() }

$p5 = [char]0x7B2C + '5' + [char]0x7AE0
$seen = 0
for ($i = 1; $i -le $doc.Paragraphs.Count; $i++) {
    $t = ParaText $doc.Paragraphs.Item($i)
    if ($t -like ($p5 + '*') -and $t -match '\t') {
        $seen++
        if ($seen -eq 2) {
            $doc.Paragraphs.Item($i).Range.Delete()
            break
        }
    }
}

$doc.Save()
$doc.Close()
$word.Quit()
[System.Runtime.Interopservices.Marshal]::ReleaseComObject($word) | Out-Null
Write-Output 'CLEAN OK'
