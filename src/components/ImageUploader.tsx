import React, { useCallback, useEffect, useState } from 'react'
import { useDropzone } from 'react-dropzone'

interface ImageUploaderProps {
	image: File | null
	disabled?: boolean
	onImageUpload: (file: File) => void
}

const ImageUploader: React.FC<ImageUploaderProps> = ({
	image,
	disabled = false,
	onImageUpload,
}) => {
	const [previewUrl, setPreviewUrl] = useState<string | null>(null)

	useEffect(() => {
		if (!image) {
			setPreviewUrl(null)
			return
		}
		const url = URL.createObjectURL(image)
		setPreviewUrl(url)
		return () => URL.revokeObjectURL(url)
	}, [image])

	const onDrop = useCallback(
		(acceptedFiles: File[]) => {
			if (disabled || acceptedFiles.length === 0) return
			onImageUpload(acceptedFiles[0])
		},
		[disabled, onImageUpload]
	)

	const { getRootProps, getInputProps, isDragActive } = useDropzone({
		onDrop,
		disabled,
		accept: {
			'image/*': ['.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp'],
		},
		multiple: false,
		maxSize: 10 * 1024 * 1024, // 10MB
	})

	return (
		<div
			className='my-8'
			onDragOver={e => e.preventDefault()}
			onDrop={e => e.preventDefault()}
		>
			<div
				{...getRootProps()}
				className={`dropzone ${isDragActive ? 'dropzone--active' : ''} ${
					disabled ? 'dropzone--disabled' : ''
				}`}
			>
				<input {...getInputProps()} />
				{isDragActive ? (
					<p className='text-lg font-medium text-green-700'>
						{image ? 'Отпустите, чтобы заменить изображение' : 'Отпустите файл здесь...'}
					</p>
				) : image && previewUrl ? (
					<div className='flex flex-col items-center gap-4 w-full'>
						<img
							src={previewUrl}
							alt='Загруженное изображение'
							className='max-w-full max-h-96 lg:max-h-[500px] xl:max-h-[600px] rounded-lg shadow-md object-contain'
						/>
						{disabled ? (
							<p className='text-green-800 font-medium'>
								Идёт анализ — область загрузки заблокирована
							</p>
						) : (
							<p className='text-gray-600 text-lg'>
								Перетащите другое изображение сюда или нажмите для выбора
							</p>
						)}
					</div>
				) : (
					<div className='flex flex-col items-center gap-4'>
						<div className='text-6xl opacity-70'>📷</div>
						<h3 className='text-2xl font-semibold text-gray-800'>
							Загрузите изображение с текстом
						</h3>
						<p className='text-gray-600 text-lg'>
							Перетащите файл сюда или нажмите для выбора
						</p>
						<p className='text-sm text-gray-500 text-center leading-relaxed'>
							Поддерживаемые форматы: PNG, JPG, JPEG, GIF, BMP, WebP
							<br />
							Максимальный размер: 10MB
						</p>
					</div>
				)}
			</div>
		</div>
	)
}

export default ImageUploader
