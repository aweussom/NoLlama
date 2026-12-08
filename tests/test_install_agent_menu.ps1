# The coding-agent menu offers an agent-flagged VLM on a discrete GPU, nowhere else.
#
#     pwsh -NoProfile -File tests\test_install_agent_menu.ps1
#
# Why: Muse Glimmer 30B (a gpu_vlm entry) passed the agent probe 4/4 on a B60
# and got "agent": true on 2026-12-08, but the menu read gpu_llm and local
# Type "llm" only, so the flag reached nobody. It is also 161-598 s a task on
# the B60 and unusable on a 140V iGPU or a CPU, so the gate is part of what is
# tested. Reads the real models.json, so a flag change shows up here. Loads
# install.ps1's functions from its AST, like test_install_fit.ps1.

$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
$script:failed = 0
function Assert-Equal($expected, $actual, $what) {
    if ("$expected" -ne "$actual") {
        Write-Host "FAIL $what`n  expected: $expected`n  actual:   $actual" -ForegroundColor Red
        $script:failed++
    } else { Write-Host "ok   $what" -ForegroundColor DarkGray }
}
$ast = [System.Management.Automation.Language.Parser]::ParseFile(
    (Join-Path $repo "install.ps1"), [ref]$null, [ref]$null)
foreach ($f in $ast.FindAll({ $args[0] -is [System.Management.Automation.Language.FunctionDefinitionAst] }, $false)) {
    . ([scriptblock]::Create($f.Extent.Text))
}
$Registry = Get-Content (Join-Path $repo "models.json") -Raw | ConvertFrom-Json
$glimmer = "OpenVINO/Muse-Glimmer-30B-int4-ov"
$coder = "OpenVINO/Qwen3-Coder-30B-A3B-Instruct-int4-ov"

function Has($list, $id) { [bool](@($list | Where-Object { $_.hf_id -eq $id }).Count) }

# --- download list ----------------------------------------------------------
$script:IsDiscreteGPU = $true
Assert-Equal $true  (Has (Get-AgentCoders "GPU") $glimmer) "dGPU + GPU: Glimmer offered for download"
Assert-Equal $true  (Has (Get-AgentCoders "GPU") $coder)   "dGPU + GPU: the LLM coder still offered"
Assert-Equal $coder ((Get-AgentCoders "GPU")[0].hf_id)     "dGPU + GPU: LLMs listed first"
Assert-Equal $false (Has (Get-AgentCoders "CPU") $glimmer) "dGPU box, CPU chosen: no Glimmer"
$script:IsDiscreteGPU = $false
Assert-Equal $false (Has (Get-AgentCoders "GPU") $glimmer) "iGPU: no Glimmer"
Assert-Equal $true  (Has (Get-AgentCoders "GPU") $coder)   "iGPU: the LLM coder still offered"
# No unflagged VLM ever leaks in.
$script:IsDiscreteGPU = $true
$vlmIds = @(Get-AgentCoders "GPU" | Where-Object { $_.hf_id -in @($Registry.gpu_vlm.hf_id) })
Assert-Equal 0 @($vlmIds | Where-Object { -not $_.agent }).Count "only agent-flagged VLMs are added"

# --- already on disk --------------------------------------------------------
$LocalModels = @(
    [PSCustomObject]@{ Name = "Muse-Glimmer-30B-int4-ov"; Path = "x"; SizeGB = 17; Type = "vlm" },
    [PSCustomObject]@{ Name = "Qwen3-VL-8B-Instruct-int4-ov"; Path = "x"; SizeGB = 6; Type = "vlm" },
    [PSCustomObject]@{ Name = "Qwen3-Coder-30B-A3B-Instruct-int4-ov"; Path = "x"; SizeGB = 16; Type = "llm" }
)
$names = { param($d) @(Get-AgentLocal -Device $d | ForEach-Object Name) -join "," }
$script:IsDiscreteGPU = $true
Assert-Equal $true  ((& $names "GPU") -match "Muse-Glimmer") "dGPU + GPU: local Glimmer listed"
Assert-Equal $false ((& $names "GPU") -match "Qwen3-VL")     "an unflagged local VLM is not"
Assert-Equal "verified agent model" (@(Get-AgentLocal -Device "GPU" | Where-Object Name -match Glimmer)[0].AgentTag) "local Glimmer tagged verified"
Assert-Equal $false ((& $names "CPU") -match "Muse-Glimmer") "CPU: local Glimmer not listed"
$script:IsDiscreteGPU = $false
Assert-Equal $false ((& $names "GPU") -match "Muse-Glimmer") "iGPU: local Glimmer not listed"
Assert-Equal $true  ((& $names "GPU") -match "Qwen3-Coder")  "iGPU: local coder still listed"

if ($script:failed) { Write-Host "$($script:failed) failure(s)" -ForegroundColor Red; exit 1 }
Write-Host "all passed" -ForegroundColor Green
