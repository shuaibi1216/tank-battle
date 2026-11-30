# 部署到 Cloudflare Pages（备用站）
# 用法：
#   1) 首次：npx wrangler@latest login      # 浏览器里点「允许」，只需一次
#   2) 部署：powershell -ExecutionPolicy Bypass -File .\deploy-cloudflare.ps1
# 首次部署后地址为 https://tank-battle.pages.dev

$ErrorActionPreference = 'Stop'
$root  = $PSScriptRoot
$stage = Join-Path $env:TEMP 'tank-battle-dist'

if (-not (Test-Path (Join-Path $root 'index.html'))) { throw "找不到 index.html，请把脚本放在项目根目录" }

Remove-Item $stage -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Path $stage | Out-Null
Copy-Item (Join-Path $root 'index.html') $stage
Write-Host "已准备发布目录: $stage"

npx --yes wrangler@latest pages deploy $stage --project-name tank-battle --commit-dirty=true
Write-Host "完成。若首次创建项目，地址为 https://tank-battle.pages.dev"
