# پروژه ۱ تحقیق در عملیات: مسئله حمل‌ونقل بهینه (Optimal Transportation)

**دانشگاه تهران — دانشکده فنی**  
پیاده‌سازی کامل الگوریتم‌های حل مسئله حمل‌ونقل (روش سیمپلکس اصلاح‌شده با تجزیه LU، روش توزیع اصلاح‌شده گرافی MODI، و نسخه شتاب‌یافته MODI با قیمت‌گذاری جزئی دوری، کشف دور با LCA و به‌روزرسانی افزایشی زیردرخت)، همراه با راستی‌آزمایی مرجع (`CVXPY` / `HiGHS`)، تحلیل حساسیت، بررسی مقیاس‌پذیری و گزارش تحلیلی کامل.

---

## ساختار فایل‌های پروژه

```text
.
├── Project1.pdf                          # صورت مسئله پروژه
├── src/
│   ├── __init__.py                       # خروجی‌های پکیج
│   ├── model.py                          # مدل‌سازی LP استاندارد، مدل بحران تولید، معیارهای KKT و تولید داده تصادفی
│   ├── initial_basis.py                  # روش گوشه شمال غربی (NWC)، کمترین هزینه (LCM) و راستی‌آزمایی درخت پوشا
│   └── solvers.py                        # Revised Simplex (LU)، MODI گرافی، Accelerated MODI و CVXPY مرجع
├── tests/
│   └── test_solvers.py                   # تست‌های واحد و راستی‌آزمایی ریاضی بخش‌های B، C، D و E
├── results/
│   ├── part_c_trace.csv                  # ردیابی گام‌به‌گام تکرارهای بخش C روی مسئله اسمی
│   ├── part_d_degenerate_trace.csv       # ردیابی نمونه تباهیده با محور صفرطول (بخش D-d)
│   ├── part_e_a_validation.csv           # نتایج مقایسه و خطاهای KKT روی مسئله اسمی (بخش E-a)
│   ├── part_e_b_scalability_raw.csv      # داده‌های خام آزمایش مقیاس‌پذیری (m=n در {5,10,25,50,100})
│   ├── part_e_b_scalability_summary.csv  # خلاصه آماری (میانه، IQR، تکرار، خطا، زمان init/opt)
│   ├── part_e_c_sensitivity.csv          # نتایج تحلیل حساسیت عملیاتی برای p در {5,10,15,20,25,30,40}
│   └── seeds_and_env.json                # بذرهای تصادفی (391..395) و مشخصات دقیق محیط اجرا
├── figures/
│   ├── scalability_time.png              # نمودار لگاریتمی زمان بهینه‌سازی بر حسب اندازه مسئله
│   ├── scalability_iterations.png        # نمودار تعداد تکرارهای محورگیری بر حسب اندازه مسئله
│   ├── scalability_init_vs_opt.png       # مقایسه زمان مقداردهی اولیه و بهینه‌سازی در ابعاد 50 و 100
│   └── operational_sensitivity.png       # نمودار هزینه کل بهینه J*(p) و میزان خرید خارجی بر حسب p
├── run_experiments.py                    # اسکریپت اصلی اجرای تمام آزمایش‌ها و تولید CSVها و نمودارها
├── build_notebook.py                     # اسکریپت ساخت نوت‌بوک
├── Project1_Optimal_Transportation.ipynb # نوت‌بوک تکمیل‌شده و اجراشده (دارای خروجی کامل)
├── report.md                             # گزارش کامل فارسی شامل تمام اثبات‌ها، جداول و تحلیل‌های بخش‌های A تا E
├── requirements.txt                      # نیازمندی‌های دقیق پایتون
└── README.md                             # راهنمای اجرا و مستندات پروژه
```

---

## بذرهای تصادفی (Random Seeds)
بر اساس سه رقم آخر شماره دانشجویی `q = 391`، آزمایش‌های بخش E(b) با بذرهای زیر اجرا شده‌اند:
- `seeds = [391, 392, 393, 394, 395]` (`np.random.default_rng(seed)`)

---

## دستورالعمل اجرا (Execution Instructions)

### ۱. نصب پیش‌نیازها
در پایتون 3.10+ (آزمایش‌شده روی `Python 3.13.5`):
```bash
pip install -r requirements.txt
```

### ۲. اجرای تست‌های واحد (Verification)
```bash
python -m unittest tests/test_solvers.py -v
```

### ۳. اجرای کامل آزمایش‌ها و بازتولید CSVها و نمودارها
```bash
python run_experiments.py --seed 391 --time-limit 60
```
*(در صورت نیاز به تغییر پایه بذر، مقدار `--seed` را تغییر دهید.)*

### ۴. اجرای نوت‌بوک Jupyter
```bash
jupyter nbconvert --to notebook --execute --inplace Project1_Optimal_Transportation.ipynb
```
یا باز کردن مستقیم فایل `Project1_Optimal_Transportation.ipynb` در VS Code / JupyterLab.
