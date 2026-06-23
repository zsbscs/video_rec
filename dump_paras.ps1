$ErrorActionPreference = 'Stop'
$docPath = 'd:\code\pytorch\video_rec\report.doc'
$outPath = 'd:\code\pytorch\video_rec\para_dump.txt'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$doc = $word.Documents.Open($docPath)
$sb = New-Object System.Text.StringBuilder
for ($i = 1; $i -le $doc.Paragraphs.Count; $i++) {
    $t = ($doc.Paragraphs.Item($i).Range.Text -replace '[\r\n]+$','')
    if ($t.Length -gt 120) { $t = $t.Substring(0,120) + '...' }
    [void]$sb.AppendLine(("{0,4}: {1}" -f $i, $t))
}
[System.IO.File]::WriteAllText($outPath, $sb.ToString(), [System.Text.Encoding]::UTF8)
$doc.Close($false)
$word.Quit()
[System.Runtime.Interopservices.Marshal]::ReleaseComObject($word) | Out-Null
