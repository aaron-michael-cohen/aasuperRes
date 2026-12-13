--[[
    aaSuperRes - One-Shot 2x Super-Resolution Storage Plugin for darktable
    Install folder: ~/.config/darktable/lua/contrib/aaSuperRes/

    Copyright (c) 2026 Aaron Michael Cohen (aaron.michael.cohen@gmail.com)

    Dual-licensed under GNU GPLv3 and a Commercial License:
    - Open-Source / Personal / darktable Use: Licensed under the GNU General
      Public License v3.0 (GPL-3.0). See LICENSE for details.
    - Proprietary / Commercial Use: Incorporation into closed-source or
      proprietary commercial software or services without GPL-3.0 compliance
      requires a separate paid commercial license from the copyright holder.
]]

local dt = require "darktable"
local du = require "lib/dtutils"

du.check_min_api_version("7.0.0", "aasuperres")

local IS_WINDOWS = dt.configuration.running_os == "windows"
local PS = IS_WINDOWS and "\\" or "/"

local function file_exists(path)
  if not path or path == "" then
    return false
  end
  local f = io.open(path, "r")
  if f then
    f:close()
    return true
  end
  return false
end

local SCRIPT_DIR = dt.configuration.config_dir .. PS .. "lua" .. PS .. "contrib" .. PS .. "aaSuperRes"
local DEFAULT_SCRIPT_PATH = SCRIPT_DIR .. PS .. "aasuperres.py"
local LOCAL_VENV_PYTHON = IS_WINDOWS
  and (SCRIPT_DIR .. "\\.venv\\Scripts\\python.exe")
  or  (SCRIPT_DIR .. "/.venv/bin/python")

dt.preferences.register(
  "aasuperres",
  "python_path",
  "file",
  "aaSuperRes: Python executable (optional override)",
  "Leave empty to use the local .venv automatically, or select a custom Python binary",
  ""
)

dt.preferences.register(
  "aasuperres",
  "longedge",
  "integer",
  "aaSuperRes: Target long edge (px, 0 = full 2x)",
  "Optional maximum long-edge dimension in pixels (set to 0 to keep full 2x output)",
  0,
  0,
  65535
)

dt.preferences.register(
  "aasuperres",
  "use_attention",
  "bool",
  "aaSuperRes: enable self-attention (~2.5-3x slower)",
  "Uses 2-layer sequential bottleneck attention for finer micro-details but longer run times",
  false
)

local function resolve_python_path()
  local custom_py = dt.preferences.read("aasuperres", "python_path", "string")
  if file_exists(custom_py) then
    return custom_py
  end
  if file_exists(LOCAL_VENV_PYTHON) then
    return LOCAL_VENV_PYTHON
  end
  return ""
end

local function unique_output_path(dir, base_name, ext)
  local candidate = dir .. PS .. base_name .. "_aasuperres." .. ext
  local counter = 1
  while file_exists(candidate) do
    candidate = string.format("%s%s%s_aasuperres_%02d.%s", dir, PS, base_name, counter, ext)
    counter = counter + 1
  end
  return candidate
end

local function supported_formats(storage, format)
  local ext = format.extension:lower()
  return ext == "tif" or ext == "tiff" or ext == "png" or ext == "jpg" or ext == "jpeg"
end

-- Runs Python command while streaming "PROGRESS:<0.0..1.0>" lines to a darktable job progress bar
local function run_with_progress(cmd, job)
  -- On Windows, wrap entire quoted command in outer quotes for cmd.exe via io.popen
  local popen_cmd = IS_WINDOWS and ('"' .. cmd .. '"') or cmd
  local pipe = io.popen(popen_cmd, "r")
  if not pipe then
    return false
  end

  for line in pipe:lines() do
    local pct = line:match("^PROGRESS:([%d%.]+)")
    if pct and job and job.valid then
      local val = tonumber(pct)
      if val then
        job.percent = math.min(1.0, math.max(0.0, val))
      end
    end
  end

  local ok = pipe:close()
  return ok == true or ok == 0
end

local function store_image(storage, image, format, filename, number, total, high_quality, extra_data)
  local py = resolve_python_path()
  local longedge = dt.preferences.read("aasuperres", "longedge", "integer")
  local use_attention = dt.preferences.read("aasuperres", "use_attention", "bool")

  if py == "" then
    dt.print("aaSuperRes error: Create .venv in " .. SCRIPT_DIR .. " or set Python path in Settings -> Lua options")
    os.remove(filename)
    return
  end

  if not file_exists(DEFAULT_SCRIPT_PATH) then
    dt.print("aaSuperRes error: Could not find aasuperres.py at " .. DEFAULT_SCRIPT_PATH)
    os.remove(filename)
    return
  end

  local out_dir = image.path
  local base_name = image.filename:match("(.+)%..+$") or image.filename

  local ext = format.extension:lower()
  if ext == "jpeg" then ext = "jpg" end
  if ext == "tiff" then ext = "tif" end

  local out_path = unique_output_path(out_dir, base_name, ext)

  -- Pass -u (unbuffered stdout) so PROGRESS lines stream immediately
  local cmd = string.format(
    '"%s" -u "%s" --input "%s" --output "%s" --progress',
    py,
    DEFAULT_SCRIPT_PATH,
    filename,
    out_path
  )

  if longedge and longedge > 0 then
    cmd = string.format('%s --longedge %d', cmd, longedge)
  end

  if use_attention then
    cmd = string.format('%s --attention', cmd)
  end

  local job_title = string.format("aaSuperRes (%d/%d): %s", number, total, image.filename)
  local job = dt.gui.create_job(job_title, true)
  job.percent = 0.0

  local start_time = os.time()
  local success = run_with_progress(cmd, job)
  local elapsed = os.time() - start_time

  job.percent = 1.0
  job.valid = false

  os.remove(filename)

  if success and file_exists(out_path) then
    local imported = dt.database.import(out_path)
    if imported then
      imported:group_with(image)
      imported.rating = image.rating
      imported.red = image.red
      imported.yellow = image.yellow
      imported.green = image.green
      imported.blue = image.blue
      imported.purple = image.purple

      for _, tag in pairs(image:get_tags()) do
        if tag.name and not tag.name:match("^darktable|") then
          imported:attach_tag(tag)
        end
      end
    end
    dt.print(string.format("aaSuperRes complete (%ds): %s", elapsed, out_path))
  else
    dt.print("aaSuperRes failed for " .. image.filename)
  end
end

dt.register_storage(
  "aasuperres",
  "aaSuperRes Super-Resolution",
  store_image,
  nil,
  supported_formats
)
