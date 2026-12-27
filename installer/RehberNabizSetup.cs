using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Reflection;
using System.Text;
using System.Threading.Tasks;
using System.Windows.Forms;

namespace RehberNabizSetup
{
    internal static class Program
    {
        [STAThread]
        private static int Main(string[] args)
        {
            ServicePointManager.SecurityProtocol =
                SecurityProtocolType.Tls12 | (SecurityProtocolType)3072;

            bool silent = false;
            bool noLaunch = false;
            bool skipOllama = false;
            string customDir = null;

            for (int i = 0; i < args.Length; i++)
            {
                if (args[i].Equals("--silent", StringComparison.OrdinalIgnoreCase))
                    silent = true;
                else if (args[i].Equals("--no-launch", StringComparison.OrdinalIgnoreCase))
                    noLaunch = true;
                else if (args[i].Equals("--skip-ollama", StringComparison.OrdinalIgnoreCase))
                    skipOllama = true;
                else if (args[i].Equals("--dir", StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                    customDir = args[++i];
            }

            if (silent)
            {
                string target = string.IsNullOrWhiteSpace(customDir)
                    ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "RehberNabiz")
                    : customDir;
                try
                {
                    var engine = new InstallerEngine(msg => Console.WriteLine(msg), pct => { });
                    engine.RunFullInstall(target, createShortcut: false, launchAfter: !noLaunch, installOllama: !skipOllama);
                    Console.WriteLine("SILENT_INSTALL_OK");
                    return 0;
                }
                catch (Exception ex)
                {
                    Console.Error.WriteLine("SILENT_INSTALL_ERROR: " + ex.Message);
                    return 1;
                }
            }

            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new SetupForm(customDir));
            return 0;
        }
    }

    internal sealed class SetupForm : Form
    {
        private readonly TextBox _txtDir;
        private readonly Button _btnBrowse;
        private readonly CheckBox _chkOllama;
        private readonly CheckBox _chkShortcut;
        private readonly CheckBox _chkLaunch;
        private readonly ProgressBar _progress;
        private readonly Label _lblStatus;
        private readonly TextBox _txtLog;
        private readonly Button _btnInstall;
        private readonly Button _btnClose;

        public SetupForm(string initialDir)
        {
            Text = "RehberNabız (SKET-AI) — Otomatik Kurulum Sihirbazı (TÜBİTAK 2204-A)";
            Size = new Size(660, 548);
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = Color.FromArgb(246, 245, 240);
            Font = new Font("Segoe UI", 9.5f);

            var header = new Panel
            {
                Dock = DockStyle.Top,
                Height = 86,
                BackColor = Color.FromArgb(24, 92, 82),
                Padding = new Padding(20, 14, 20, 10)
            };
            var lblTitle = new Label
            {
                Text = "RehberNabız (SKET-AI) Kurulum Sihirbazı",
                ForeColor = Color.White,
                Font = new Font("Segoe UI", 15f, FontStyle.Bold),
                AutoSize = true,
                Location = new Point(20, 14)
            };
            var lblSub = new Label
            {
                Text = "Ortaokul Öğrencilerinde (LGS Hazırlık) Sınav Kaygısı Erken Tespit & KVKK Uyumlu Rehberlik Sistemi",
                ForeColor = Color.FromArgb(215, 236, 230),
                Font = new Font("Segoe UI", 9.2f),
                AutoSize = true,
                Location = new Point(21, 48)
            };
            header.Controls.Add(lblTitle);
            header.Controls.Add(lblSub);
            Controls.Add(header);

            var lblInfo = new Label
            {
                Text = "Bu sihirbaz Python 3.12 ortamını, yapay zeka/ses kütüphanelerini ve isteğe bağlı yerel Ollama AI motorunu (qwen2.5:1.5b, %100 çevrimdışı yerel ağ) otomatik indirip kurar.",
                Location = new Point(20, 98),
                Size = new Size(605, 38),
                ForeColor = Color.FromArgb(45, 58, 66)
            };
            Controls.Add(lblInfo);

            var lblDir = new Label
            {
                Text = "Kurulum Klasörü:",
                Location = new Point(20, 144),
                AutoSize = true,
                Font = new Font("Segoe UI", 9.2f, FontStyle.Bold)
            };
            Controls.Add(lblDir);

            string defaultDir = string.IsNullOrWhiteSpace(initialDir)
                ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "RehberNabiz")
                : initialDir;

            _txtDir = new TextBox
            {
                Text = defaultDir,
                Location = new Point(20, 166),
                Size = new Size(505, 26)
            };
            Controls.Add(_txtDir);

            _btnBrowse = new Button
            {
                Text = "Gözat...",
                Location = new Point(535, 165),
                Size = new Size(90, 27),
                BackColor = Color.White,
                FlatStyle = FlatStyle.System
            };
            _btnBrowse.Click += (s, e) =>
            {
                using (var dlg = new FolderBrowserDialog())
                {
                    dlg.SelectedPath = _txtDir.Text;
                    if (dlg.ShowDialog() == DialogResult.OK)
                        _txtDir.Text = dlg.SelectedPath;
                }
            };
            Controls.Add(_btnBrowse);

            _chkOllama = new CheckBox
            {
                Text = "Yerel Ollama AI motorunu ve hafif Türkçe modeli (qwen2.5:1.5b, ~1 GB) otomatik kur",
                Checked = true,
                AutoSize = true,
                Location = new Point(20, 200)
            };
            Controls.Add(_chkOllama);

            _chkShortcut = new CheckBox
            {
                Text = "Masaüstüne 'RehberNabız' kısayolu oluştur",
                Checked = true,
                AutoSize = true,
                Location = new Point(20, 224)
            };
            Controls.Add(_chkShortcut);

            _chkLaunch = new CheckBox
            {
                Text = "Kurulum tamamlandığında uygulamayı (yerel ağda) ve tarayıcıyı otomatik başlat",
                Checked = true,
                AutoSize = true,
                Location = new Point(20, 248)
            };
            Controls.Add(_chkLaunch);

            _lblStatus = new Label
            {
                Text = "Kuruluma hazır. Başlamak için 'Kurulumu Başlat' butonuna tıklayın.",
                Location = new Point(20, 280),
                Size = new Size(605, 20),
                ForeColor = Color.FromArgb(24, 92, 82),
                Font = new Font("Segoe UI", 9.2f, FontStyle.Bold)
            };
            Controls.Add(_lblStatus);

            _progress = new ProgressBar
            {
                Location = new Point(20, 304),
                Size = new Size(605, 22),
                Minimum = 0,
                Maximum = 100
            };
            Controls.Add(_progress);

            _txtLog = new TextBox
            {
                Location = new Point(20, 336),
                Size = new Size(605, 114),
                Multiline = true,
                ReadOnly = true,
                ScrollBars = ScrollBars.Vertical,
                BackColor = Color.FromArgb(28, 38, 43),
                ForeColor = Color.FromArgb(228, 240, 236),
                Font = new Font("Consolas", 8.5f)
            };
            Controls.Add(_txtLog);

            _btnInstall = new Button
            {
                Text = "Kurulumu Başlat",
                Location = new Point(375, 462),
                Size = new Size(145, 34),
                BackColor = Color.FromArgb(24, 92, 82),
                ForeColor = Color.White,
                FlatStyle = FlatStyle.Flat,
                Font = new Font("Segoe UI", 9.5f, FontStyle.Bold)
            };
            _btnInstall.FlatAppearance.BorderSize = 0;
            _btnInstall.Click += OnInstallClick;
            Controls.Add(_btnInstall);

            _btnClose = new Button
            {
                Text = "Kapat",
                Location = new Point(530, 462),
                Size = new Size(95, 34),
                BackColor = Color.White,
                FlatStyle = FlatStyle.System
            };
            _btnClose.Click += (s, e) => Close();
            Controls.Add(_btnClose);
        }

        private void AppendLog(string line)
        {
            if (InvokeRequired)
            {
                BeginInvoke(new Action<string>(AppendLog), line);
                return;
            }
            _txtLog.AppendText(line + Environment.NewLine);
            _lblStatus.Text = line.Length > 86 ? line.Substring(0, 86) + "..." : line;
        }

        private void SetProgress(int pct)
        {
            if (InvokeRequired)
            {
                BeginInvoke(new Action<int>(SetProgress), pct);
                return;
            }
            _progress.Value = Math.Max(0, Math.Min(100, pct));
        }

        private async void OnInstallClick(object sender, EventArgs e)
        {
            string targetDir = _txtDir.Text.Trim();
            if (string.IsNullOrWhiteSpace(targetDir))
            {
                MessageBox.Show("Lütfen geçerli bir kurulum klasörü seçin.", "Uyarı", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }

            _btnInstall.Enabled = false;
            _btnBrowse.Enabled = false;
            _txtDir.Enabled = false;
            _chkOllama.Enabled = false;
            _chkShortcut.Enabled = false;
            _chkLaunch.Enabled = false;
            _txtLog.Clear();

            bool installOllama = _chkOllama.Checked;
            bool shortcut = _chkShortcut.Checked;
            bool launch = _chkLaunch.Checked;

            try
            {
                await Task.Run(() =>
                {
                    var engine = new InstallerEngine(AppendLog, SetProgress);
                    engine.RunFullInstall(targetDir, shortcut, launch, installOllama);
                });

                SetProgress(100);
                _lblStatus.Text = "Kurulum başarıyla tamamlandı!";
                MessageBox.Show(
                    "RehberNabız (SKET-AI) başarıyla kuruldu!\n\nWeb Arayüzü: http://127.0.0.1:8000\nKurulum Klasörü: " + targetDir,
                    "Kurulum Tamamlandı",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Information);
            }
            catch (Exception ex)
            {
                AppendLog("HATA: " + ex.Message);
                MessageBox.Show("Kurulum sırasında bir hata oluştu:\n\n" + ex.Message, "Kurulum Hatası", MessageBoxButtons.OK, MessageBoxIcon.Error);
                _btnInstall.Enabled = true;
                _btnBrowse.Enabled = true;
                _txtDir.Enabled = true;
            }
        }
    }

    internal sealed class InstallerEngine
    {
        private readonly Action<string> _log;
        private readonly Action<int> _progress;
        private const string ResourceName = "RehberNabizPayload.zip";
        private const string UvDownloadUrl = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip";
        private const string OllamaSetupUrl = "https://ollama.com/download/OllamaSetup.exe";
        private const string DefaultOllamaModel = "qwen2.5:1.5b";

        public InstallerEngine(Action<string> log, Action<int> progress)
        {
            _log = log;
            _progress = progress;
        }

        public void RunFullInstall(string targetDir, bool createShortcut, bool launchAfter, bool installOllama = true)
        {
            Directory.CreateDirectory(targetDir);
            _progress(8);
            _log("[1/7] Proje dosyaları çıkarılıyor: " + targetDir);
            ExtractEmbeddedPayload(targetDir);

            _progress(18);
            _log("[2/7] Paket yöneticisi (uv) kontrol ediliyor...");
            string uvPath = EnsureUv(targetDir);
            _log("      uv hazır: " + uvPath);

            _progress(32);
            _log("[3/7] Python 3.12 sanal ortamı (.venv) oluşturuluyor (gerekirse Python otomatik indirilir)...");
            string venvDir = Path.Combine(targetDir, ".venv");
            RunProcess(uvPath, "venv --python 3.12 --allow-existing \"" + venvDir + "\"", targetDir);

            string venvPython = Path.Combine(venvDir, "Scripts", "python.exe");
            if (!File.Exists(venvPython))
                throw new InvalidOperationException("Sanal ortam Python çalıştırılabilir dosyası bulunamadı: " + venvPython);

            _progress(48);
            _log("[4/7] Gerekli yapay zeka, ses ve web kütüphaneleri indiriliyor (FastAPI, librosa, scikit-learn)...");
            string reqPath = Path.Combine(targetDir, "requirements.txt");
            RunProcess(uvPath, "pip install --python \"" + venvPython + "\" -r \"" + reqPath + "\"", targetDir);

            _progress(64);
            _log("[5/7] Yerel çok modlu analiz paketi ve sıfır-PII demo veritabanı hazırlanıyor...");
            RunProcess(
                venvPython,
                "-c \"from ml.analyzer import MultimodalAnxietyAnalyzer; from backend.database import init_db, DB_PATH; a=MultimodalAnxietyAnalyzer(auto_train=True); init_db(DB_PATH); print('MODEL_READY')\"",
                targetDir);

            if (installOllama)
            {
                _progress(74);
                _log("[6/7] Yerel Ollama AI motoru ve " + DefaultOllamaModel + " modeli hazırlanıyor (çevrimdışı yerel ağ)...");
                try
                {
                    SetupOllamaAndModel(targetDir);
                }
                catch (Exception ex)
                {
                    _log("      UYARI: Ollama kurulumu atlandı (" + ex.Message + "). Uygulama yerel ML motoruyla sorunsuz çalışacaktır.");
                }
            }
            else
            {
                _log("[6/7] Ollama kurulumu kullanıcı tercihiyle atlandı (yerel ML motoru kullanılacak).");
            }

            _progress(92);
            _log("[7/7] Yerel ağ başlatıcı betiği ve kısayollar oluşturuluyor...");
            string launcherBat = CreateSmartLauncher(targetDir);
            if (createShortcut)
            {
                CreateDesktopShortcut(launcherBat, targetDir);
                _log("      Masaüstü kısayolu oluşturuldu: RehberNabız.lnk");
            }

            _progress(100);
            _log("Kurulum başarıyla tamamlandı!");

            if (launchAfter)
            {
                _log("Uygulama (yerel ağ + tarayıcı) başlatılıyor: http://127.0.0.1:8000 ...");
                Process.Start(new ProcessStartInfo
                {
                    FileName = launcherBat,
                    WorkingDirectory = targetDir,
                    UseShellExecute = true
                });
            }
        }

        private void SetupOllamaAndModel(string targetDir)
        {
            string ollamaExe = FindOllamaExe();
            if (string.IsNullOrEmpty(ollamaExe))
            {
                _log("      Ollama bulunamadı; resmi Windows kurulumu indiriliyor...");
                string toolsDir = Path.Combine(targetDir, "tools");
                Directory.CreateDirectory(toolsDir);
                string setupPath = Path.Combine(toolsDir, "OllamaSetup.exe");
                using (var wc = new WebClient())
                {
                    wc.Headers.Add("User-Agent", "RehberNabiz-Setup/1.1");
                    wc.DownloadFile(OllamaSetupUrl, setupPath);
                }
                _log("      Ollama sessiz kuruluyor...");
                RunProcess(setupPath, "/VERYSILENT /NORESTART", targetDir);
                try { File.Delete(setupPath); } catch { }
                ollamaExe = FindOllamaExe();
            }

            if (string.IsNullOrEmpty(ollamaExe))
                throw new InvalidOperationException("ollama.exe kurulum sonrası bulunamadı.");

            _log("      Ollama hazır: " + ollamaExe);
            if (!IsOllamaRunning())
            {
                _log("      Yerel Ollama servisi arka planda başlatılıyor...");
                Process.Start(new ProcessStartInfo
                {
                    FileName = ollamaExe,
                    Arguments = "serve",
                    UseShellExecute = false,
                    CreateNoWindow = true
                });
                for (int i = 0; i < 15; i++)
                {
                    System.Threading.Thread.Sleep(700);
                    if (IsOllamaRunning()) break;
                }
            }

            _log("      Yerel Türkçe model indiriliyor: " + DefaultOllamaModel + " (~1 GB, tek seferlik)...");
            RunProcess(ollamaExe, "pull " + DefaultOllamaModel, targetDir);
            _log("      Ollama modeli hazır: " + DefaultOllamaModel);
        }

        private static string FindOllamaExe()
        {
            string localOllama = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "Programs", "Ollama", "ollama.exe");
            if (File.Exists(localOllama))
                return localOllama;
            return FindInPath("ollama.exe");
        }

        private static bool IsOllamaRunning()
        {
            try
            {
                var req = (HttpWebRequest)WebRequest.Create("http://127.0.0.1:11434/api/tags");
                req.Timeout = 1200;
                using (var resp = (HttpWebResponse)req.GetResponse())
                    return resp.StatusCode == HttpStatusCode.OK;
            }
            catch
            {
                return false;
            }
        }

        private void ExtractEmbeddedPayload(string targetDir)
        {
            var asm = Assembly.GetExecutingAssembly();
            using (Stream stream = asm.GetManifestResourceStream(ResourceName))
            {
                if (stream == null)
                    throw new InvalidOperationException("Gömülü kurulum arşivi bulunamadı: " + ResourceName);

                using (var archive = new ZipArchive(stream, ZipArchiveMode.Read))
                {
                    foreach (var entry in archive.Entries)
                    {
                        if (string.IsNullOrEmpty(entry.Name))
                            continue;
                        string destPath = Path.GetFullPath(Path.Combine(targetDir, entry.FullName));
                        string dir = Path.GetDirectoryName(destPath);
                        if (!string.IsNullOrEmpty(dir))
                            Directory.CreateDirectory(dir);
                        entry.ExtractToFile(destPath, overwrite: true);
                    }
                }
            }
        }

        private string EnsureUv(string targetDir)
        {
            string localTool = Path.Combine(targetDir, "tools", "uv.exe");
            if (File.Exists(localTool))
                return localTool;

            string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            string[] candidates =
            {
                Path.Combine(userProfile, ".local", "bin", "uv.exe"),
                Path.Combine(userProfile, ".cargo", "bin", "uv.exe"),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData), "Python", "Python315", "Scripts", "uv.exe"),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData), "Python", "Python312", "Scripts", "uv.exe")
            };
            foreach (string c in candidates)
            {
                if (File.Exists(c))
                    return c;
            }

            string fromPath = FindInPath("uv.exe");
            if (!string.IsNullOrEmpty(fromPath))
                return fromPath;

            // Otomatik indir
            _log("      uv bulunamadı; Astral resmi Windows sürümü indiriliyor...");
            string toolsDir = Path.Combine(targetDir, "tools");
            Directory.CreateDirectory(toolsDir);
            string zipFile = Path.Combine(toolsDir, "uv.zip");
            using (var wc = new WebClient())
            {
                wc.Headers.Add("User-Agent", "RehberNabiz-Setup/1.0");
                wc.DownloadFile(UvDownloadUrl, zipFile);
            }
            using (var archive = ZipFile.OpenRead(zipFile))
            {
                foreach (var entry in archive.Entries)
                {
                    if (entry.Name.Equals("uv.exe", StringComparison.OrdinalIgnoreCase))
                    {
                        entry.ExtractToFile(localTool, overwrite: true);
                        break;
                    }
                }
            }
            try { File.Delete(zipFile); } catch { }
            if (!File.Exists(localTool))
                throw new InvalidOperationException("uv.exe indirilemedi veya çıkarılamadı.");
            return localTool;
        }

        private static string FindInPath(string exeName)
        {
            string pathEnv = Environment.GetEnvironmentVariable("PATH") ?? "";
            foreach (string part in pathEnv.Split(';'))
            {
                try
                {
                    string full = Path.Combine(part.Trim(), exeName);
                    if (File.Exists(full))
                        return full;
                }
                catch { }
            }
            return null;
        }

        private void RunProcess(string fileName, string arguments, string workingDir)
        {
            var psi = new ProcessStartInfo
            {
                FileName = fileName,
                Arguments = arguments,
                WorkingDirectory = workingDir,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8
            };
            using (var proc = new Process { StartInfo = psi })
            {
                var errBuf = new StringBuilder();
                proc.OutputDataReceived += (s, e) => { if (!string.IsNullOrWhiteSpace(e.Data)) _log("      " + e.Data); };
                proc.ErrorDataReceived += (s, e) =>
                {
                    if (!string.IsNullOrWhiteSpace(e.Data))
                    {
                        errBuf.AppendLine(e.Data);
                        _log("      " + e.Data);
                    }
                };
                proc.Start();
                proc.BeginOutputReadLine();
                proc.BeginErrorReadLine();
                proc.WaitForExit();
                if (proc.ExitCode != 0)
                    throw new InvalidOperationException("Komut başarısız oldu (kod " + proc.ExitCode + "): " + fileName + " " + arguments + "\n" + errBuf);
            }
        }

        private static string CreateSmartLauncher(string targetDir)
        {
            string batPath = Path.Combine(targetDir, "RehberNabiz_Baslat.bat");
            string content =
                "@echo off\r\n" +
                "chcp 65001 >nul\r\n" +
                "cd /d \"%~dp0\"\r\n" +
                "echo ============================================================\r\n" +
                "echo   RehberNabiz (SKET-AI) - %100 Yerel Ag & Ollama Surumu\r\n" +
                "echo   Bu PC: http://127.0.0.1:8000\r\n" +
                "echo   Okul Yerel Agi (LAN): http://[BU-PC-IP]:8000\r\n" +
                "echo ============================================================\r\n" +
                "if exist \"%LOCALAPPDATA%\\Programs\\Ollama\\ollama.exe\" (\r\n" +
                "    powershell -NoProfile -Command \"try { Invoke-RestMethod http://127.0.0.1:11434/api/tags -TimeoutSec 1 | Out-Null } catch { Start-Process '%LOCALAPPDATA%\\Programs\\Ollama\\ollama.exe' -ArgumentList 'serve' -WindowStyle Hidden }\"\r\n" +
                ")\r\n" +
                "start \"\" cmd /c \"timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000\"\r\n" +
                "\".venv\\Scripts\\uvicorn.exe\" backend.main:app --host 0.0.0.0 --port 8000\r\n" +
                "pause\r\n";
            File.WriteAllText(batPath, content, new UTF8Encoding(false));
            return batPath;
        }

        private void CreateDesktopShortcut(string launcherBat, string targetDir)
        {
            string desktop = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
            string lnkPath = Path.Combine(desktop, "RehberNabız.lnk");
            string ps =
                "$ws = New-Object -ComObject WScript.Shell; " +
                "$s = $ws.CreateShortcut('" + lnkPath.Replace("'", "''") + "'); " +
                "$s.TargetPath = '" + launcherBat.Replace("'", "''") + "'; " +
                "$s.WorkingDirectory = '" + targetDir.Replace("'", "''") + "'; " +
                "$s.Description = 'RehberNabız (SKET-AI) - Sınav Kaygısı Erken Tespit Sistemi'; " +
                "$s.Save();";
            RunProcess("powershell.exe", "-NoProfile -ExecutionPolicy Bypass -Command \"" + ps.Replace("\"", "\\\"") + "\"", targetDir);
        }
    }
}
