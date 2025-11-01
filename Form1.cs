using Emgu.CV;
using Emgu.CV.CvEnum;
using Emgu.CV.Face;
using Emgu.CV.Structure;
using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Windows.Forms;

namespace FaceRecognitionApp
{
    public partial class Form1 : Form
    {
        private VideoCapture camera;
        private CascadeClassifier faceDetector;
        private LBPHFaceRecognizer faceRecognizer;
        private bool isTrained = false;
        private SpeechSynthesizer speech = new SpeechSynthesizer();

        public Form1()
        {
            InitializeComponent();

            // Cascade dosyasını projenin çalışma dizininden al
            string xmlPath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "face_cascade.xml");

            // Dosya var mı kontrolü
            if (!File.Exists(xmlPath))
            {
                MessageBox.Show("Cascade dosyası bulunamadı!\n\nBeklenen konum:\n" + xmlPath,
                    "Hata", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }

            // İlk satırı kontrol edelim
            string firstLine = File.ReadLines(xmlPath).FirstOrDefault() ?? "BOŞ DOSYA!";
            if (!firstLine.Contains("<?xml"))
            {
                MessageBox.Show("XML dosyası bozuk görünüyor. İlk satır:\n" + firstLine,
                    "Geçersiz XML", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }

            // Cascade başlat
            faceDetector = new CascadeClassifier(xmlPath);

            // Tanıyıcıyı oluştur
            faceRecognizer = new LBPHFaceRecognizer(1, 8, 8, 8, 100);

            // Var olan model dosyasını yükle (varsa)
            try
            {
                if (File.Exists("model.yml"))
                {
                    faceRecognizer.Read("model.yml");
                    isTrained = true;
                }
            }
            catch { /* modele erişilemezse sessiz geç */ }
        }

        private void btnKameraBaslat_Click(object sender, EventArgs e)
        {
            try
            {
                camera = new VideoCapture();
                camera.ImageGrabbed += Kamera_ImageGrabbed;
                camera.Start();
                lblDurum.Text = "Kamera baslatildi.";
            }
            catch (Exception ex)
            {
                MessageBox.Show("Kamera baslatilamadi: " + ex.Message);
            }
        }

        private void Kamera_ImageGrabbed(object sender, EventArgs e)
        {
            Mat frame = new Mat();
            try
            {
                camera.Retrieve(frame);
                if (frame.IsEmpty)
                    return;

                var img = frame.ToImage<Bgr, byte>();
                var gri = img.Convert<Gray, byte>();

                var yuzler = faceDetector.DetectMultiScale(
                    gri,
                    1.2,
                    6,
                    new Size(60, 60));

                foreach (var rect in yuzler)
                {
                    CvInvoke.Rectangle(img, rect, new MCvScalar(0, 255, 0), 2);

                    if (isTrained)
                    {
                        using var yuz = gri.Copy(rect).Resize(100, 100, Inter.Cubic);
                        var result = faceRecognizer.Predict(yuz);
                        string text = $"ID:{result.Label} conf:{result.Distance:0.0}";
                        CvInvoke.PutText(img, text, new Point(rect.X, rect.Y - 8),
                            FontFace.HersheySimplex, 0.6, new MCvScalar(0, 255, 0), 2);
                    }
                }

                
                if (pictureBox1.InvokeRequired)
                {
                    pictureBox1.BeginInvoke(new Action(() =>
                    {
                        pictureBox1.Image?.Dispose();
                        pictureBox1.Image = img.ToBitmap();
                    }));
                }
                else
                {
                    pictureBox1.Image?.Dispose();
                    pictureBox1.Image = img.ToBitmap();
                }
            }
            catch
            {
                
            }
        }
        private void pictureBox1_Click(object sender, EventArgs e)
        {
          
        }
        private void btnKaydet_Click(object sender, EventArgs e)
        {
            if (camera == null)
            {
                MessageBox.Show("Kamera açık değil!");
                return;
            }

            Mat frame = new Mat();
            camera.Retrieve(frame);
            var img = frame.ToImage<Bgr, byte>();
            var gri = img.Convert<Gray, byte>();
            var yuzler = faceDetector.DetectMultiScale(gri, 1.2, 6, new Size(60, 60));

            if (yuzler.Length > 0)
            {
                var yuz = gri.Copy(yuzler[0]).Resize(100, 100, Inter.Cubic);
                Directory.CreateDirectory("faces");
               
                string fileName = $"sample_{DateTime.Now:yyyyMMdd_HHmmss}.jpg";
                string fullPath = Path.Combine("faces", fileName);
                yuz.Save(fullPath);
                lblDurum.Text = "Yüz kaydedildi!";
            }
            else
            {
                lblDurum.Text = "Yüz algılanamadı!";
            }
        }

        private void btnTani_Click(object sender, EventArgs e)
        {
            
            if (!Directory.Exists("faces") || Directory.GetFiles("faces", "*.jpg").Length == 0)
            {
                MessageBox.Show("Eğitim için kayıtlı yüz bulunamadı!");
                return;
            }

            var images = new List<Image<Gray, byte>>();
            var labels = new List<int>();
            foreach (var path in Directory.GetFiles("faces", "*.jpg"))
            {
                images.Add(new Image<Gray, byte>(path));
                labels.Add(1); // tek kişi için aynı etiket
            }

            using (var imageArray = new Emgu.CV.Util.VectorOfMat())
            {
                foreach (var img in images)
                {
                    imageArray.Push(img.Mat);
                }

                using (var labelsMat = new Mat(labels.Count, 1, DepthType.Cv32S, 1))
                {
                    for (int i = 0; i < labels.Count; i++)
                    {
                        var value = new int[] { labels[i] };
                        using (var valueMat = new Mat(1, 1, DepthType.Cv32S, 1))
                        {
                            valueMat.SetTo(value);
                            valueMat.CopyTo(new Mat(labelsMat, new Rectangle(0, i, 1, 1)));
                        }
                    }

                    faceRecognizer.Train(imageArray, labelsMat);
                    faceRecognizer.Write("model.yml");
                    isTrained = true;
                    lblDurum.Text = "Eğitildi!";
                }
            }
        }

        protected override void OnFormClosing(FormClosingEventArgs e)
        {
            try
            {
                if (camera != null)
                {
                    camera.ImageGrabbed -= Kamera_ImageGrabbed;
                    if (camera.IsOpened)
                        camera.Stop();
                    camera.Dispose();
                    camera = null;
                }
            }
            catch { }
            base.OnFormClosing(e);
        }

        private void lblDurum_Click(object sender, EventArgs e)
        {

        }
    }
}