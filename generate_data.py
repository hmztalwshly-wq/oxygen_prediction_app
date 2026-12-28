"""Regenerate the project's synthetic demonstration dataset."""
import argparse
import os
import main

parser = argparse.ArgumentParser(description='إنشاء ملف بيانات تدريب اصطناعي تعليمي.')
parser.add_argument('--force', action='store_true', help='استبدال الملف الموجود بعد طلب صريح عبر هذا الخيار.')
parser.add_argument('--rows', type=int, default=5000, help='عدد السجلات، الافتراضي 5000.')
args = parser.parse_args()
if args.rows < 20:
    parser.error('عدد السجلات يجب أن يكون 20 أو أكثر.')
if os.path.exists(main.DATA_PATH):
    if not args.force:
        parser.error('الملف موجود. استخدم --force إذا كنت تريد استبداله.')
    os.remove(main.DATA_PATH)
main.make_dataset(n=args.rows)
print(f'تم إنشاء {args.rows} سجل اصطناعي في {main.DATA_PATH}')
