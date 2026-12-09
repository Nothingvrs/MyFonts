import React, { useEffect, useState } from 'react'
import { apiClient, type FontMatch } from '../services/apiClient'

interface FontAnalyzerProps {
	image: File
	onAnalysisStart: () => void
	onAnalysisComplete: (results: FontMatch[], error?: string) => void
}

const FontAnalyzer: React.FC<FontAnalyzerProps> = ({
	image,
	onAnalysisStart,
	onAnalysisComplete,
}) => {
	const [isServerConnected, setIsServerConnected] = useState<boolean | null>(
		null
	)
	const [isPending, setIsPending] = useState<boolean>(false)

	useEffect(() => {
		// Проверяем подключение к backend серверу
		const checkBackendConnection = async () => {
			try {
				console.log('Проверяем подключение к backend серверу...')
				const isConnected = await apiClient.checkServerConnection()
				setIsServerConnected(isConnected)

				if (isConnected) {
					console.log('✅ Backend сервер доступен')
				} else {
					console.log('❌ Backend сервер недоступен')
				}
			} catch (error) {
				console.error('Ошибка при проверке подключения:', error)
				setIsServerConnected(false)
			}
		}

		checkBackendConnection()
	}, [image])

	const analyzeImage = async () => {
		if (isPending) return
		if (isServerConnected === null) {
			console.warn('Проверка подключения к серверу еще не завершена')
			return
		}

		if (!isServerConnected) {
			console.error('Backend сервер недоступен')
			// Показываем mock данные как fallback
			generateMockResults()
			return
		}

		onAnalysisStart()
		setIsPending(true)

		try {
			console.log('Отправляем изображение на backend для анализа...')

			// Используем API клиент для отправки изображения на backend
			const result = await apiClient.analyzeFont(image)

			console.log('Получен результат от backend:', result)

			if (result.success) {
				onAnalysisComplete(result.matches)
			} else {
				onAnalysisComplete([], result.message)
			}
		} catch (error: any) {
			console.error('Ошибка при анализе через backend:', error)
			const message =
				typeof error?.message === 'string'
					? error.message
					: 'Техническая ошибка анализа'
			onAnalysisComplete([], message)
		} finally {
			setIsPending(false)
		}
	}

	const generateMockResults = () => {
		const mockResults: FontMatch[] = [
			{ name: 'Times New Roman', confidence: 0.85 },
			{ name: 'Georgia', confidence: 0.72 },
			{ name: 'PT Serif', confidence: 0.68 },
			{ name: 'Liberation Serif', confidence: 0.61 },
			{ name: 'DejaVu Sans', confidence: 0.55 },
			{ name: 'Arial', confidence: 0.48 },
			{ name: 'Open Sans', confidence: 0.42 },
			{ name: 'Roboto', confidence: 0.38 },
			{ name: 'PT Sans', confidence: 0.33 },
			{ name: 'Source Sans Pro', confidence: 0.28 },
		]
		onAnalysisComplete(mockResults)
	}

	return (
		<div className='my-8 text-center'>
			<button
				onClick={analyzeImage}
				disabled={!isServerConnected || isPending}
				className={`text-lg px-8 py-3 rounded-lg font-semibold border-2 border-white transition-colors duration-200 ${
					isServerConnected && !isPending
						? 'bg-white text-green-800 shadow-md hover:bg-green-50 hover:shadow-lg'
						: 'bg-white/20 text-white/60 border-white/30 cursor-not-allowed'
				}`}
			>
				{isServerConnected ? (
					isPending ? (
						<span className='inline-flex items-center gap-2'>
							<span className='w-4 h-4 border-2 border-green-700 border-t-transparent rounded-full animate-spin'></span>
							<span>
								Анализируем изображение. Дождитесь окончания анализа…
							</span>
						</span>
					) : (
						'🔬 Анализировать шрифт (AI)'
					)
				) : (
					'Проверяем сервер...'
				)}
			</button>
		</div>
	)
}

export default FontAnalyzer
