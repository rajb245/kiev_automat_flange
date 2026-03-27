param(
    [string]$DeviceName = 'Brother MFC-J870DW',
    [string]$OutputBaseName = 'scan_capture',
    [ValidateSet('BMP', 'JPEG')]
    [string]$Format = 'BMP',
    [int]$JpegQuality = 90
)

$ErrorActionPreference = 'Stop'

function Get-WiaDeviceInfo {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Name
    )

    $manager = New-Object -ComObject WIA.DeviceManager
    $deviceInfo = $manager.DeviceInfos |
        Where-Object { $_.Properties.Item('Name').Value -like "$Name*" } |
        Select-Object -First 1

    if (-not $deviceInfo) {
        throw "WIA device '$Name' was not found."
    }

    return $deviceInfo
}

function Save-AsJpeg {
    param(
        [Parameter(Mandatory = $true)]
        [string]$BmpPath,
        [Parameter(Mandatory = $true)]
        [string]$JpegPath,
        [Parameter(Mandatory = $true)]
        [int]$Quality
    )

    Add-Type -AssemblyName System.Drawing

    $image = [System.Drawing.Image]::FromFile($BmpPath)
    try {
        $codec = [System.Drawing.Imaging.ImageCodecInfo]::GetImageEncoders() |
            Where-Object { $_.MimeType -eq 'image/jpeg' } |
            Select-Object -First 1

        if (-not $codec) {
            throw 'JPEG encoder is not available.'
        }

        $encoder = [System.Drawing.Imaging.Encoder]::Quality
        $params = New-Object System.Drawing.Imaging.EncoderParameters 1
        $params.Param[0] = New-Object System.Drawing.Imaging.EncoderParameter($encoder, [long]$Quality)
        $image.Save($JpegPath, $codec, $params)
    }
    finally {
        $image.Dispose()
    }
}

function Set-WiaPropertyValue {
    param(
        [Parameter(Mandatory = $true)]
        $Properties,
        [Parameter(Mandatory = $true)]
        [int]$PropertyId,
        [Parameter(Mandatory = $true)]
        $Value
    )

    try {
        $property = $Properties | Where-Object { $_.PropertyID -eq $PropertyId } | Select-Object -First 1
        if ($property) {
            $property.Value = $Value
        }
    }
    catch {
        # Some WIA drivers expose read-only properties; ignore unsupported assignments.
    }
}

$basePath = Join-Path (Get-Location) $OutputBaseName
$bmpPath = "$basePath.bmp"
$jpgPath = "$basePath.jpg"
$wiaBmp = '{B96B3CAB-0728-11D3-9D7B-0000F81EF32E}'

$device = (Get-WiaDeviceInfo -Name $DeviceName).Connect()
$item = $device.Items | Select-Object -First 1

if (-not $item) {
    throw "No scan item is available on '$DeviceName'."
}

$maxHorizontalResolution = $device.Properties | Where-Object { $_.PropertyID -eq 3090 } | Select-Object -ExpandProperty Value -First 1
$maxVerticalResolution = $device.Properties | Where-Object { $_.PropertyID -eq 3091 } | Select-Object -ExpandProperty Value -First 1

if ($maxHorizontalResolution) {
    Set-WiaPropertyValue -Properties $item.Properties -PropertyId 6147 -Value $maxHorizontalResolution
}

if ($maxVerticalResolution) {
    Set-WiaPropertyValue -Properties $item.Properties -PropertyId 6148 -Value $maxVerticalResolution
}

$image = $item.Transfer($wiaBmp)
$image.SaveFile($bmpPath)

if ($Format -eq 'JPEG') {
    Save-AsJpeg -BmpPath $bmpPath -JpegPath $jpgPath -Quality $JpegQuality
    Get-Item $jpgPath
}
else {
    Get-Item $bmpPath
}
